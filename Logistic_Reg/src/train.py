"""
train.py — Logistic Regression hyperparameter experiments + final model.

What this script does, in plain words:
  1. Splits the official training file 80/20 (stratified) into train / validation.
     The official test file is NOT touched here  it is saved for evaluate.py,
     so none of our choices can be tuned to the test set by accident.
  2. Fits the preprocessor (scaling + encoding) on the 80% train part only.
  3. Tries every combination of
        C            in {0.001, 0.01, 0.1, 1, 10, 100}   (regularisation strength)
        penalty      in {l1, l2}
        class_weight in {default, balanced}
     = 24 models, and scores each one on the validation split.
  4. Picks the winner by validation PR-AUC. We use PR-AUC rather than accuracy
     because it does not depend on a single threshold and focuses on how well
     we rank attacks above normal traffic.
  5. Saves the winner, plus the same model with the *other* class weighting so
     evaluate.py can compare default vs balanced per attack category.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

import preprocessing as pp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "data" / "raw"
MODEL_DIR = ROOT / "saved_model"
RESULTS = ROOT / "results"

# Small C = strong regularisation (simpler model), large C = weak regularisation.
# A log-spaced grid covers both extremes without too many fits.
            #VStron,                 vweak
C_VALUES = [0.001, 0.01, 0.1, 1, 10, 100]
PENALTIES = ["l1", "l2"] #L1 = Lasso abs val of coeff(eliminates some coeffs to 0), 
#L2 = Ridge squared coeff. reduces magnitude of coeffs but keeps all features in model.
CLASS_WEIGHTS = [None, "balanced"]
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_split():
    df = pd.read_csv(DATA / "UNSW_NB15_training-set.csv")
    X, y = df[pp.ALL_FEATURES], df[pp.TARGET_COLUMN]
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=pp.SEED)


def make_model(C, penalty, class_weight) -> LogisticRegression:
    # liblinear supports both l1 and l2 for binary problems
    return LogisticRegression(C=C, penalty=penalty, class_weight=class_weight,
                              solver="liblinear", max_iter=2000, random_state=pp.SEED)

def val_metrics(y, prob, thr=0.5) -> dict:
    # Attack (label 1)  FPR = false alarm rate 
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "pr_auc": average_precision_score(y, prob),
        "roc_auc": roc_auc_score(y, prob),
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred), #from prediction how much were really attack 
        "recall": recall_score(y, pred), #of all actuall attacks how much were correctly attack?
        "fpr": fp / (fp + tn),
    }


def main() -> None:
    X_tr, X_val, y_tr, y_val = load_split()
    # Fit scaler/encoder on train only, then just apply to validation.
    pre = pp.build_preprocessor()
    Xt_tr = pp.fit_transform_train(pre, X_tr)
    Xt_val = pp.transform(pre, X_val)

    # GridSearch over all combinations of hyperparameters then save the results to CSV.
    # TO save the winner and its class-weight twin without refitting.
    rows, models = [], {}

    for cw in CLASS_WEIGHTS:
        for pen in PENALTIES:
            for C in C_VALUES:
                t0 = time.time()
                m = make_model(C, pen, cw).fit(Xt_tr, y_tr)
                row = {"C": C, 
                       "penalty": pen,
                        "class_weight": cw or "default",
                       **val_metrics(y_val, m.predict_proba(Xt_val)[:, 1]), #prop of attack class
                       "n_nonzero_coef": int(np.count_nonzero(m.coef_)),
                       "fit_seconds": round(time.time() - t0, 1)}
                rows.append(row)
                models[(C, pen, row["class_weight"])] = m
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    log = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log.round(4).to_csv(RESULTS / "hyperparameter_comparison.csv", index=False)

    # The top row of the sorted log is our final configuration; its "twin" is
    # identical except for class weighting.
    best = log.iloc[0]
    key = (best["C"], best["penalty"], best["class_weight"])
    other_cw = "balanced" if key[2] == "default" else "default"
    alt_key = (key[0], key[1], other_cw)

    # Threshold tuning on VALIDATION only (test stays untouched). Each saved model
    # gets its own threshold so the default-vs-balanced comparison stays fair.
    # Pick = highest F1; the table keeps precision/recall/FPR for the trade-off discussion.
    thr_rows, thresholds = [], {}
    for k in (key, alt_key):
        prob_val = models[k].predict_proba(Xt_val)[:, 1]
        rows_k = [{"class_weight": k[2], "threshold": t, **val_metrics(y_val, prob_val, t)}
                  for t in THRESHOLDS]
        thresholds[k] = max(rows_k, key=lambda r: r["f1"])["threshold"]
        thr_rows += rows_k
    thr_log = pd.DataFrame(thr_rows).drop(columns=["pr_auc", "roc_auc"])  # same at every threshold
    thr_log.round(4).to_csv(RESULTS / "threshold_tuning_validation.csv", index=False)
    print("\nValidation threshold tuning:\n", thr_log.round(4).to_string(index=False))
    print("Chosen thresholds (max F1):", {k[2]: t for k, t in thresholds.items()})

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[key], MODEL_DIR / "logistic_regression.joblib")
    joblib.dump(models[alt_key], MODEL_DIR / "logistic_regression_alt_weight.joblib")
    pp.save_preprocessor(pre, MODEL_DIR / "preprocessor.joblib")
    (MODEL_DIR / "selected_config.json").write_text(json.dumps({
        "selection_metric": "validation PR-AUC",
        "threshold_selection": "max validation F1 over 0.1..0.9",
        "final": {"C": key[0], "penalty": key[1], "class_weight": key[2],
                  "threshold": thresholds[key]},
        "alt_weight_counterpart": {"C": alt_key[0], "penalty": alt_key[1], "class_weight": alt_key[2],
                                   "threshold": thresholds[alt_key]},
        "validation_metrics_at_0.5": {k: float(best[k]) for k in ["pr_auc", "roc_auc", "f1", "precision", "recall", "fpr"]},
    }, indent=2), encoding="utf-8")
    print("\nSelected:", key, "| saved to", MODEL_DIR)


if __name__ == "__main__":
    main()
