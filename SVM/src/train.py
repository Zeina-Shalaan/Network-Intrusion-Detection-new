"""Compare linear SVM configurations and run a separate RBF feasibility test."""
from pathlib import Path
import json
import time
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)
from preprocessing import ROOT, prepare_split, make_preprocessor, RANDOM_STATE
from resource_monitor import fit_with_resource_metrics

METRICS_DIR = ROOT / "results" / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_pipeline(name, pipeline, X_fit, y_fit, X_eval, y_eval, metadata):
    seconds, cpu_seconds, peak_rss_mb = fit_with_resource_metrics(pipeline, X_fit, y_fit)
    scores = pipeline.decision_function(X_eval)
    predictions = (scores >= 0).astype(int)
    return {
        "experiment": name, **metadata,
        "accuracy": accuracy_score(y_eval, predictions),
        "precision_attack": precision_score(y_eval, predictions, zero_division=0),
        "recall_attack": recall_score(y_eval, predictions, zero_division=0),
        "f1_attack": f1_score(y_eval, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_eval, scores),
        "average_precision_pr_auc": average_precision_score(y_eval, scores),
        "training_seconds": seconds,
        "training_cpu_seconds": cpu_seconds,
        "peak_process_rss_mb": peak_rss_mb
    }

def main():
    X_train, X_val, y_train, y_val, _, _ = prepare_split()
    rows = []

    # Linear experiments use the complete 80% training split.
    for C in [0.01, 0.1, 1.0, 10.0]:
        for weight in [None, "balanced"]:
            pipeline = Pipeline([
                ("preprocess", make_preprocessor(X_train)),
                ("model", LinearSVC(C=C, class_weight=weight, random_state=RANDOM_STATE,
                                    max_iter=20000, dual="auto"))
            ])
            rows.append(evaluate_pipeline(
                f"LinearSVC_C{C}_weight{weight}", pipeline, X_train, y_train, X_val, y_val,
                {"kernel": "linear", "C": C, "gamma": "not_applicable",
                 "class_weight": str(weight), "training_rows": len(X_train),
                 "evaluation_rows": len(X_val), "experiment_group": "full_train_linear"}
            ))

    # RBF is expensive: use a stratified 5,000-row fit subset and 5,000-row validation subset.
    # These diagnostic scores are not directly comparable to full-split linear experiments.
    rbf_fit_n = min(5000, len(X_train))
    rbf_eval_n = min(5000, len(X_val))
    X_rbf_fit, _, y_rbf_fit, _ = train_test_split(
        X_train, y_train, train_size=rbf_fit_n, random_state=RANDOM_STATE, stratify=y_train
    )
    X_rbf_eval, _, y_rbf_eval, _ = train_test_split(
        X_val, y_val, train_size=rbf_eval_n, random_state=RANDOM_STATE, stratify=y_val
    )
    for C in [0.1, 1.0, 10.0]:
        for gamma in ["scale", 0.01, 0.1]:
            pipeline = Pipeline([
                ("preprocess", make_preprocessor(X_rbf_fit)),
                ("model", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced",
                              cache_size=1000))
            ])
            rows.append(evaluate_pipeline(
                f"RBF_C{C}_gamma{gamma}", pipeline, X_rbf_fit, y_rbf_fit,
                X_rbf_eval, y_rbf_eval,
                {"kernel": "rbf", "C": C, "gamma": str(gamma),
                 "class_weight": "balanced", "training_rows": len(X_rbf_fit),
                 "evaluation_rows": len(X_rbf_eval), "experiment_group": "rbf_subset_diagnostic"}
            ))

    results = pd.DataFrame(rows)
    results.to_csv(METRICS_DIR / "svm_comparison.csv", index=False)

    # Select only among full-training-split LinearSVC candidates.
    linear = results[results["experiment_group"] == "full_train_linear"].copy()
    linear = linear.sort_values(
        ["f1_attack", "average_precision_pr_auc", "recall_attack"],
        ascending=False
    )
    best = linear.iloc[0]
    config = {
        "selection_rule": "Highest validation attack F1; tie-break by average precision, then attack recall.",
        "selected_from": "full_train_linear only",
        "kernel": "linear",
        "C": float(best["C"]),
        "class_weight": None if best["class_weight"] == "None" else best["class_weight"],
        "gamma": None,
        "validation_f1_attack": float(best["f1_attack"]),
        "validation_average_precision": float(best["average_precision_pr_auc"]),
        "validation_recall_attack": float(best["recall_attack"]),
        "validation_fpr": None,
        "note": "RBF subset results are feasibility diagnostics and are not eligible for automatic final selection."
    }
    (METRICS_DIR / "best_model_config.json").write_text(json.dumps(config, indent=2))
    print(results.sort_values(["experiment_group", "f1_attack"], ascending=[True, False]).to_string(index=False))
    print("\nSelected final LinearSVC configuration (validation only):")
    print(json.dumps(config, indent=2))
    print(f"\nSaved comparison: {METRICS_DIR / 'svm_comparison.csv'}")

if __name__ == "__main__":
    main()
