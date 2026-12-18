"""
evaluate.py — final evaluation on the official UNSW-NB15 test set.

This is the only place the official test set is used. Everything was chosen
in train.py on the validation split; here we just load the saved preprocessor
and model, transform the test data (no refitting!), and report what we see.

Run it after train.py:   python evaluate.py

Outputs (results/):
  metrics.json, classification_report.txt, confusion_matrix.png, roc_curve.png,
  pr_curve.png, threshold_tradeoff.csv, coefficients.csv, coefficients.png,
  permutation_importance.csv/.png, per_category_recall.csv (default vs balanced).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline

import preprocessing as pp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_DATA = ROOT.parent / "data" / "raw"
MODEL_DIR = ROOT / "saved_model"
RESULTS = ROOT / "results"


def binary_metrics(y, prob, thr=0.5) -> dict:
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "fpr": fp / (fp + tn), "roc_auc": roc_auc_score(y, prob),
            "pr_auc": average_precision_score(y, prob),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Load the preprocessor and both models (final model vs alternative) from disk.
    pre = pp.load_preprocessor(MODEL_DIR / "preprocessor.joblib")
    clf = joblib.load(MODEL_DIR / "logistic_regression.joblib")
    alt = joblib.load(MODEL_DIR / "logistic_regression_alt_weight.joblib")
    cfg = json.loads((MODEL_DIR / "selected_config.json").read_text(encoding="utf-8"))

    test = pd.read_csv(RAW_DATA / "UNSW_NB15_testing-set.csv")
    # attack_cat was cleaned in the EDA notebook and stored row-by-row next to
    # the label. We never feed it to the model it's only for the per-category
    # breakdown — but it must line up with the test rows, so we check.
    cats = pd.read_csv(DATA / "analysis" / "test_attackcat_aligned.csv", index_col=0)
    assert (cats["label"].values == test["label"].values).all(), "attack_cat file misaligned"
    #start evaluation on test set.
    X, y = test[pp.ALL_FEATURES], test[pp.TARGET_COLUMN].values
    Xt = pp.transform(pre, X)
    prob = clf.predict_proba(Xt)[:, 1]  #probability of final model
    prob_alt = alt.predict_proba(Xt)[:, 1] #probability of alternative model 
    # Thresholds were tuned on validation in train.py, never on test.
    thr, thr_alt = cfg["final"]["threshold"], cfg["alt_weight_counterpart"]["threshold"]
    pred = (prob >= thr).astype(int)
    # --- headline metrics ---
    # We report the twin model (other class weight) too,
    # so the class-weighting comparison uses the same test rows.
    metrics = { "final": {**cfg["final"],
                **binary_metrics(y, prob, thr)},
                "alt_weight": {**cfg["alt_weight_counterpart"],
                **binary_metrics(y, prob_alt, thr_alt)}
                }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    report = classification_report(y, pred, target_names=["Normal", "Attack"], digits=4)
    (RESULTS / "classification_report.txt").write_text(report, encoding="utf-8")
    print(report)

    # confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Normal", "Attack"],
                                            cmap="Blues", values_format="d", ax=ax)
    ax.set_title(f"Confusion matrix — official test set (threshold {thr})")
    save(fig, "confusion_matrix.png")
    # ROC curve
    fig, ax = plt.subplots(figsize=(5, 4.5))
    RocCurveDisplay.from_predictions(y, prob, name="Final LR", ax=ax)
    RocCurveDisplay.from_predictions(y, prob_alt, name=f"{cfg['alt_weight_counterpart']['class_weight']} weight", ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curve — official test set")
    save(fig, "roc_curve.png")
    # precision-recall curve 
    fig, ax = plt.subplots(figsize=(5, 4.5))
    PrecisionRecallDisplay.from_predictions(y, prob, name="Final LR", ax=ax)
    PrecisionRecallDisplay.from_predictions(y, prob_alt, name=f"{cfg['alt_weight_counterpart']['class_weight']} weight", ax=ax)
    ax.axhline(y.mean(), color="k", ls="--", lw=1, label=f"Chance ({y.mean():.2f})")
    ax.legend(loc="lower left")
    ax.set_title("Precision–Recall curve — official test set")
    save(fig, "pr_curve.png")

    # --- precision/recall trade-off across thresholds ---
    # Lower threshold =  more attacks but  more false alarms higherthreshold = fewer false alarms but more missed attacks
   
    tradeoff = pd.DataFrame([{"threshold": t, 
                              **{k: v for k, v in binary_metrics(y, prob, t).items()
                                                  if k in ("precision", "recall", "f1", "fpr", "fp", "fn")}}
                             for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]])
    tradeoff.round(4).to_csv(RESULTS / "threshold_tradeoff.csv", index=False)
    print(tradeoff.round(4).to_string(index=False))

    # --- coefficient analysis ---
    # The nice thing about LR: each coefficient is readable. Positive = pushes
    # towards "attack", negative = towards "normal". Numeric features are
    # standardised (per 1 std), one-hot ones are per category, so compare
    # magnitudes within each type rather than across them.
    coefs = pd.DataFrame({"feature": pp.get_feature_names_out(pre), "coef": clf.coef_[0]})
    coefs["abs"] = coefs["coef"].abs()
    coefs = coefs.sort_values("abs", ascending=False)
    coefs.drop(columns="abs").round(4).to_csv(RESULTS / "coefficients.csv", index=False)
    top = coefs.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top["feature"], top["coef"], color=np.where(top["coef"] > 0, "#c0392b", "#2471a3"))
    ax.set_xlabel("Coefficient (log-odds of attack per unit / per std)")
    ax.set_title("Top 20 LR coefficients (red → attack, blue → normal)")
    save(fig, "coefficients.png")

    # --- permutation importance on the 42 raw features ---
    # Coefficients can mislead when features are correlated (e.g. sbytes/smean).
    # Permutation importance asks a simpler question: "if I shuffle this column,
    # how much worse does the model get?" Done on raw columns via the full
    # pipeline, so proto/service/state each count as ONE feature.
    # shortcut: 20k-row subsample, n_repeats=5; use the full test set if run time allows
    rng = np.random.RandomState(pp.SEED)
    idx = rng.choice(len(X), size=20000, replace=False)
    pipe = make_pipeline(pre, clf)
    pi = permutation_importance(pipe, X.iloc[idx], y[idx], scoring="average_precision",
                                n_repeats=5, random_state=pp.SEED, n_jobs=-1)
    pimp = pd.DataFrame({"feature": pp.ALL_FEATURES, "pr_auc_drop_mean": pi.importances_mean,
                         "pr_auc_drop_std": pi.importances_std}).sort_values("pr_auc_drop_mean", ascending=False)
    pimp.round(5).to_csv(RESULTS / "permutation_importance.csv", index=False)
    top = pimp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["pr_auc_drop_mean"], xerr=top["pr_auc_drop_std"], color="#7d3c98")
    ax.set_xlabel("Mean drop in PR-AUC when permuted")
    ax.set_title("Permutation importance (top 15 raw features)")
    save(fig, "permutation_importance.png")

    # --- per-category recall, default vs balanced class weight ---
    # Binary accuracy hides a lot: Generic/Exploits dominate the attacks, so a
    # model can look strong while missing rare ones like Worms or Shellcode.
    # Here we check each category separately, for both class weightings.
    final_cw, alt_cw = cfg["final"]["class_weight"], cfg["alt_weight_counterpart"]["class_weight"]
    df = pd.DataFrame({"cat": cats["attack_cat_clean"].values,
                       final_cw: pred, alt_cw: (prob_alt >= thr_alt).astype(int)})
    # recall for attack categories; for Normal the column is the share flagged as attack (FPR)
    per_cat = df.groupby("cat").agg(n=("cat", "size"), **{f"detect_rate_{c}": (c, "mean") for c in (final_cw, alt_cw)})
    per_cat["delta_balanced_minus_default"] = per_cat["detect_rate_balanced"] - per_cat["detect_rate_default"]
    per_cat = per_cat.sort_values("n")
    per_cat.round(4).to_csv(RESULTS / "per_category_recall.csv")
    print(per_cat.round(4).to_string())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(per_cat))
    ax.bar(xs - 0.2, per_cat["detect_rate_default"], 0.4, label="default")
    ax.bar(xs + 0.2, per_cat["detect_rate_balanced"], 0.4, label="balanced")
    ax.set_xticks(xs, [f"{c}\n(n={n})" for c, n in zip(per_cat.index, per_cat["n"])], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Flagged as attack (recall; FPR for Normal)")
    ax.set_title("Per-category detection rate by class weighting — test set")
    ax.legend()
    save(fig, "per_category_recall.png")
    print("Saved results to", RESULTS)


if __name__ == "__main__":
    main()
