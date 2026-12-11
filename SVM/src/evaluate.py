"""Final one-time evaluation on the untouched official UNSW-NB15 test set."""
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve)
from preprocessing import (ROOT, TRAIN_FILE, TEST_FILE, TARGET, CATEGORY,
                           DROP_FROM_FEATURES, load_training_data, validate_dataset,
                           make_preprocessor, RANDOM_STATE)
from resource_monitor import fit_with_resource_metrics

def main():
    config_file = ROOT / "results" / "metrics" / "best_model_config.json"
    if not config_file.exists():
        raise FileNotFoundError("Run python src/train.py and review validation results first.")
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Official test CSV not found: {TEST_FILE}")

    config = json.loads(config_file.read_text())
    train_df = load_training_data()
    test_df = pd.read_csv(TEST_FILE, low_memory=False)
    validate_dataset(test_df, "official testing")
    y_train = train_df[TARGET].astype(int)
    y_test = test_df[TARGET].astype(int)
    categories = (test_df[CATEGORY].fillna("Unknown").astype(str).str.strip()
                  if CATEGORY in test_df.columns else pd.Series("Unknown", index=test_df.index))
    X_train = train_df.drop(columns=[c for c in DROP_FROM_FEATURES if c in train_df.columns])
    X_test = test_df.drop(columns=[c for c in DROP_FROM_FEATURES if c in test_df.columns])
    if set(X_train.columns) != set(X_test.columns):
        raise ValueError("Training and official test feature columns do not match.")
    X_test = X_test[X_train.columns]

    # Current project selection rule chooses LinearSVC from full-data linear experiments.
    model = Pipeline([
        ("preprocess", make_preprocessor(X_train)),
        ("model", LinearSVC(C=float(config["C"]), class_weight=config["class_weight"],
                            random_state=RANDOM_STATE, max_iter=20000, dual="auto"))
    ])
    training_seconds, training_cpu_seconds, peak_process_rss_mb = fit_with_resource_metrics(
        model, X_train, y_train
    )

    # Official test is used only here, after the model configuration is fixed.
    scores = model.decision_function(X_test)
    predictions = (scores >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "model": "LinearSVC",
        "kernel": "linear",
        "C": float(config["C"]),
        "class_weight": config["class_weight"],
        "training_seconds": training_seconds,
        "training_cpu_seconds": training_cpu_seconds,
        "peak_process_rss_mb": peak_process_rss_mb,
        "test_records": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_attack": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_attack": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_attack": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision_pr_auc": float(average_precision_score(y_test, scores)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }

    metrics_dir = ROOT / "results" / "metrics"
    plots_dir = ROOT / "results" / "plots"
    predictions_dir = ROOT / "results" / "predictions"
    model_dir = ROOT / "saved_model"
    for folder in [metrics_dir, plots_dir, predictions_dir, model_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    (metrics_dir / "official_test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (metrics_dir / "classification_report.txt").write_text(
        classification_report(y_test, predictions, target_names=["Normal", "Attack"], zero_division=0)
    )
    pd.DataFrame({
        "actual_label": y_test.to_numpy(),
        "predicted_label": predictions,
        "decision_score": scores,
        "attack_cat": categories.to_numpy()
    }).to_csv(predictions_dir / "official_test_predictions.csv", index=False)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))
    matrix = np.array([[tn, fp], [fn, tp]])
    ax.imshow(matrix)
    ax.set_xticks([0, 1], ["Normal", "Attack"])
    ax.set_yticks([0, 1], ["Normal", "Attack"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("LinearSVC — Official Test Confusion Matrix")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(plots_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="LinearSVC — Official Test ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "roc_curve.png", dpi=200)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_test, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"Average precision = {metrics['average_precision_pr_auc']:.4f}")
    ax.set(xlabel="Recall", ylabel="Precision",
           title="LinearSVC — Official Test Precision-Recall Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "precision_recall_curve.png", dpi=200)
    plt.close(fig)

    joblib.dump(model, model_dir / "svm_final_pipeline.joblib")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {model_dir / 'svm_final_pipeline.joblib'}")

if __name__ == "__main__":
    main()
