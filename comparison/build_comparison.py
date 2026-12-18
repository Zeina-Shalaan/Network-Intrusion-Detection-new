"""Verify comparability across the four models and build RQ1–RQ3 tables and plots.

This read-only integration script never retrains models or alters individual
workstream outputs. It runs assert checks on the official UNSW-NB15 splits and
all four models' test predictions, writes the three comparison CSVs, and calls
comparison/plot_comparison.py to render the PNG charts.

Run from the repository root:
    python comparison/build_comparison.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from plot_comparison import MODEL_ORDER, generate_all_plots

RANDOM_STATE = 42
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
COMP_DIR = REPO_ROOT / "comparison"
PLOTS_DIR = COMP_DIR / "comparison_plots"

TRAIN_CSV = RAW_DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_CSV = RAW_DATA_DIR / "UNSW_NB15_testing-set.csv"

EXPECTED_TRAIN_ROWS = 175_341
EXPECTED_TEST_ROWS = 82_332
EXPECTED_ATTACK_CATEGORIES = [
    "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers",
    "Generic", "Reconnaissance", "Shellcode", "Worms",
]

LR_NUMERIC_FEATURES = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports",
]
LR_ALL_FEATURES = LR_NUMERIC_FEATURES + ["proto", "service", "state"]


def load_and_verify_raw_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official UNSW-NB15 CSVs and assert schema, class counts, and hygiene."""
    assert TRAIN_CSV.exists(), f"Missing training CSV: {TRAIN_CSV}"
    assert TEST_CSV.exists(), f"Missing testing CSV: {TEST_CSV}"

    train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
    test_df = pd.read_csv(TEST_CSV, low_memory=False)

    assert len(train_df) == EXPECTED_TRAIN_ROWS, f"Unexpected train rows: {len(train_df)}"
    assert len(test_df) == EXPECTED_TEST_ROWS, f"Unexpected test rows: {len(test_df)}"
    assert list(train_df.columns) == list(test_df.columns), "Train/test columns differ."

    for split_name, df in [("train", train_df), ("test", test_df)]:
        assert not df["label"].isna().any(), f"Missing labels in {split_name}"
        assert set(df["label"].astype(int).unique()) == {0, 1}, f"Non-binary labels in {split_name}"
        assert not df["attack_cat"].isna().any(), f"Missing attack_cat in {split_name}"
        assert df["id"].is_unique, f"Duplicate id values in {split_name}"
        df["attack_cat"] = df["attack_cat"].astype(str).str.strip()

    assert int((train_df["label"] == 0).sum()) == 56_000
    assert int((train_df["label"] == 1).sum()) == 119_341
    assert int((test_df["label"] == 0).sum()) == 37_000
    assert int((test_df["label"] == 1).sum()) == 45_332

    observed_cats = sorted(set(test_df.loc[test_df["label"] == 1, "attack_cat"].unique()))
    assert observed_cats == EXPECTED_ATTACK_CATEGORIES, f"Unexpected categories: {observed_cats}"
    return train_df, test_df


def load_and_verify_predictions(test_df: pd.DataFrame) -> dict[str, dict]:
    """Load all four models' test predictions and assert exact row-by-row alignment."""
    ref_y = test_df["label"].astype(int).to_numpy()
    ref_cat = test_df["attack_cat"].astype(str).str.strip().to_numpy()

    lr_rep = pd.read_csv(REPO_ROOT / "Logistic_Reg/results/lr_final_test_metrics.csv").iloc[0]
    dt_rep = json.loads((REPO_ROOT / "decision Tree/results/final_test_metrics.json").read_text(encoding="utf-8"))
    svm_rep = json.loads((REPO_ROOT / "SVM/results/metrics/official_test_metrics.json").read_text(encoding="utf-8"))
    rf_rep = pd.read_csv(REPO_ROOT / "Random forest/results/final_test_metrics.csv").iloc[0]

    sources = {
        "Logistic Regression": {
            "path": REPO_ROOT / "Logistic_Reg/results/lr_final_test_predictions.csv",
            "cols": ("actual", "predicted", "attack_probability"),
            "train_time": float(lr_rep["Training_Time"]),
            "reported_f1": float(lr_rep["F1"]),
            "reported_fpr": float(lr_rep["FPR"]),
        },
        "Decision Tree": {
            "path": REPO_ROOT / "decision Tree/results/test_predictions.csv",
            "cols": ("y_true", "y_pred", "y_prob"),
            "train_time": float(dt_rep["train_time_sec"]),
            "reported_f1": float(dt_rep["f1"]),
            "reported_fpr": float(dt_rep["fpr"]),
        },
        "SVM": {
            "path": REPO_ROOT / "SVM/results/predictions/official_test_predictions.csv",
            "cols": ("actual_label", "predicted_label", "decision_score"),
            "train_time": float(svm_rep["training_seconds"]),
            "reported_f1": float(svm_rep["f1_attack"]),
            "reported_fpr": float(svm_rep["false_positive_rate"]),
        },
        "Random Forest": {
            "path": REPO_ROOT / "Random forest/results/final_test_predictions.csv",
            "cols": ("actual", "predicted", "attack_probability"),
            "train_time": float(rf_rep["Training_Time"]),
            "reported_f1": float(rf_rep["F1"]),
            "reported_fpr": float(rf_rep["FPR"]),
        },
    }

    verified: dict[str, dict] = {}
    for model_name in MODEL_ORDER:
        spec = sources[model_name]
        assert spec["path"].exists(), f"Missing prediction CSV: {spec['path']}"
        df = pd.read_csv(spec["path"])
        y_col, pred_col, score_col = spec["cols"]

        assert len(df) == EXPECTED_TEST_ROWS, f"{model_name}: expected {EXPECTED_TEST_ROWS} rows"
        for col in (y_col, pred_col, score_col, "attack_cat"):
            assert col in df.columns and not df[col].isna().any(), f"{model_name}: invalid {col}"

        y_true = df[y_col].astype(int).to_numpy()
        y_pred = df[pred_col].astype(int).to_numpy()
        scores = df[score_col].astype(float).to_numpy()
        cats = df["attack_cat"].astype(str).str.strip().to_numpy()

        assert np.array_equal(y_true, ref_y), f"{model_name}: y_true misaligned with test set."
        assert np.array_equal(cats, ref_cat), f"{model_name}: attack_cat misaligned with test set."
        assert set(np.unique(y_pred)).issubset({0, 1}), f"{model_name}: non-binary predictions."

        tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        assert abs(float(f1_score(y_true, y_pred, pos_label=1)) - spec["reported_f1"]) < 1e-4
        assert abs(float(fp / (fp + tn)) - spec["reported_fpr"]) < 1e-4

        verified[model_name] = {
            "y_true": y_true, "y_pred": y_pred, "score": scores,
            "attack_cat": cats, "train_time": spec["train_time"],
        }
    return verified


def build_rq1_comparison_table(verified: dict[str, dict]) -> pd.DataFrame:
    """Compute RQ1 official test metrics table and save comparison_table.csv."""
    rows = []
    for model_name in MODEL_ORDER:
        d = verified[model_name]
        tn, fp, fn, tp = confusion_matrix(d["y_true"], d["y_pred"], labels=[0, 1]).ravel()
        rows.append({
            "Model": model_name,
            "Accuracy": round(float(accuracy_score(d["y_true"], d["y_pred"])), 4),
            "Precision": round(float(precision_score(d["y_true"], d["y_pred"], pos_label=1)), 4),
            "Attack_Recall": round(float(recall_score(d["y_true"], d["y_pred"], pos_label=1)), 4),
            "F1_Score": round(float(f1_score(d["y_true"], d["y_pred"], pos_label=1)), 4),
            "ROC_AUC": round(float(roc_auc_score(d["y_true"], d["score"])), 4),
            "PR_AUC": round(float(average_precision_score(d["y_true"], d["score"])), 4),
            "FPR": round(float(fp / (fp + tn)), 4),
            "Training_Time_Sec": round(float(d["train_time"]), 2),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        })
    table = pd.DataFrame(rows)
    table.to_csv(COMP_DIR / "comparison_table.csv", index=False)
    return table


def _load_top10_perm(path: Path, model: str, repeats: int, rename: dict | None = None) -> pd.DataFrame:
    """Load and standardize a saved validation Attack-F1 permutation CSV."""
    df = pd.read_csv(path)
    if rename:
        df = df.rename(columns=rename)
    df = df.sort_values("Importance_Mean", ascending=False).head(10).reset_index(drop=True)
    df["Model"] = model
    df["Rank"] = np.arange(1, len(df) + 1)
    df["Scoring_Metric"] = "attack_f1"
    df["N_Repeats"] = repeats
    return df


def build_rq2_permutation_importance(train_df: pd.DataFrame) -> pd.DataFrame:
    """Combine Top-10 validation Attack-F1 permutation importance for all 4 models."""
    lr_pre = REPO_ROOT / "Logistic_Reg/saved_model/preprocessor.joblib"
    lr_clf = REPO_ROOT / "Logistic_Reg/saved_model/logistic_regression.joblib"
    cached_perm = COMP_DIR / "permutation_importance.csv"

    if lr_pre.exists() and lr_clf.exists():
        pipe = make_pipeline(joblib.load(lr_pre), joblib.load(lr_clf))
        X_all, y_all = train_df[LR_ALL_FEATURES], train_df["label"].astype(int)
        _, X_val, _, y_val = train_test_split(
            X_all, y_all, test_size=0.20, stratify=y_all, random_state=RANDOM_STATE
        )
        assert len(X_val) == 35_069
        res = permutation_importance(
            pipe, X_val, y_val,
            scoring=make_scorer(f1_score, pos_label=1, zero_division=0),
            n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1,
        )
        lr_df = pd.DataFrame({
            "Feature": LR_ALL_FEATURES,
            "Importance_Mean": res.importances_mean,
            "Importance_Std": res.importances_std,
        }).sort_values("Importance_Mean", ascending=False).head(10).reset_index(drop=True)
        lr_df["Model"], lr_df["Rank"] = "Logistic Regression", np.arange(1, 11)
        lr_df["Scoring_Metric"], lr_df["N_Repeats"] = "attack_f1", 5
    elif cached_perm.exists():
        print("   Note: LR .joblib not present; reusing saved LR rows in permutation_importance.csv.")
        lr_df = pd.read_csv(cached_perm)
        lr_df = lr_df.loc[lr_df["Model"] == "Logistic Regression"].copy()
        assert len(lr_df) == 10
    else:
        raise FileNotFoundError("Missing saved LR model files. Run Logistic_Reg/src/train.py first.")

    rename_lower = {
        "feature": "Feature",
        "importance_mean": "Importance_Mean",
        "importance_std": "Importance_Std",
    }
    dt_df = _load_top10_perm(
        REPO_ROOT / "decision Tree/results/rq2_permutation_importance.csv",
        "Decision Tree", 10, rename_lower,
    )
    svm_df = _load_top10_perm(
        REPO_ROOT / "SVM/results/metrics/permutation_importance.csv",
        "SVM", 5, rename_lower,
    )
    rf_df = _load_top10_perm(
        REPO_ROOT / "Random forest/results/random_forest_permutation_importance.csv",
        "Random Forest", 5,
    )

    cols = ["Model", "Rank", "Feature", "Importance_Mean", "Importance_Std", "Scoring_Metric", "N_Repeats"]
    combined = pd.concat([lr_df[cols], dt_df[cols], svm_df[cols], rf_df[cols]], ignore_index=True)
    combined["Importance_Mean"] = combined["Importance_Mean"].round(6)
    combined["Importance_Std"] = combined["Importance_Std"].round(6)
    combined.to_csv(COMP_DIR / "permutation_importance.csv", index=False)
    return combined


def build_rq3_category_recall(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    verified: dict[str, dict],
) -> pd.DataFrame:
    """Compute per-category recall across all 9 attack categories and save CSV."""
    train_counts = train_df["attack_cat"].value_counts().to_dict()
    test_counts = test_df["attack_cat"].value_counts().to_dict()
    col_map = {
        "Logistic Regression": "LR_Recall",
        "Decision Tree": "DT_Recall",
        "SVM": "SVM_Recall",
        "Random Forest": "RF_Recall",
    }
    rows = []
    for cat in EXPECTED_ATTACK_CATEGORIES:
        row = {
            "Attack_Category": cat,
            "Train_Records": int(train_counts[cat]),
            "Test_Records": int(test_counts[cat]),
        }
        for model_name, out_col in col_map.items():
            mask = verified[model_name]["attack_cat"] == cat
            assert int(mask.sum()) == int(test_counts[cat])
            row[out_col] = round(float((verified[model_name]["y_pred"][mask] == 1).mean()), 4)
        rows.append(row)

    cat_df = pd.DataFrame(rows).sort_values("Train_Records", ascending=True).reset_index(drop=True)
    cat_df.to_csv(COMP_DIR / "category_recall.csv", index=False)
    return cat_df


def main() -> None:
    """Run comparability assertions and generate all RQ1–RQ3 tables and plots."""
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Verifying official UNSW-NB15 raw datasets...")
    train_df, test_df = load_and_verify_raw_datasets()
    print(f"   PASS: train={train_df.shape}, test={test_df.shape}")

    print("2. Verifying row-by-row prediction alignment across all 4 models...")
    verified = load_and_verify_predictions(test_df)
    print("   PASS: all 4 prediction files match official test labels & attack_cat.")

    print("3. Building RQ1 comparison_table.csv...")
    comp_df = build_rq1_comparison_table(verified)
    print(comp_df.to_string(index=False))

    print("\n4. Building RQ2 permutation_importance.csv (Attack-F1 on validation)...")
    perm_df = build_rq2_permutation_importance(train_df)
    for model_name in MODEL_ORDER:
        top5 = perm_df.loc[perm_df["Model"] == model_name, "Feature"].head(5).tolist()
        print(f"   {model_name} Top-5: {', '.join(top5)}")

    print("\n5. Building RQ3 category_recall.csv...")
    cat_df = build_rq3_category_recall(train_df, test_df, verified)
    print(cat_df.to_string(index=False))

    print("\n6. Generating RQ1–RQ3 plots in comparison/comparison_plots/...")
    generate_all_plots(comp_df, perm_df, cat_df, verified, PLOTS_DIR)
    print("   Done! All tables and plots saved to comparison/.")


if __name__ == "__main__":
    main()
