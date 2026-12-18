"""
Evaluate the saved Random Forest pipeline on the official UNSW-NB15 test set.

The official test set is used only for final evaluation. Permutation
importance is calculated separately on a validation split from the
official training set, following the project plan.

Run:
    python src/evaluate.py

Set RUN_PERMUTATION_IMPORTANCE = False to skip the more time-consuming
permutation-importance calculation.
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.base import clone

from preprocessing import prepare_dataset


# Paths are built from this file's location, so the script works from any folder
PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_DIR.parent / "data" / "raw" / "UNSW_NB15_training-set.csv"
TEST_PATH = PROJECT_DIR.parent / "data" / "raw" / "UNSW_NB15_testing-set.csv"
MODEL_PATH = PROJECT_DIR / "saved_model" / "random_forest_final.joblib"
RESULTS_DIR = PROJECT_DIR / "results"

RANDOM_STATE = 42
# Permutation importance is slow, so it's off by default
RUN_PERMUTATION_IMPORTANCE = False
PERMUTATION_REPEATS = 5


# Draw the confusion matrix with the count written in each square and save it as an image
def save_confusion_matrix_plot(matrix, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Normal (0)", "Attack (1)"],
        yticklabels=["Normal (0)", "Attack (1)"],
        xlabel="Predicted label",
        ylabel="Actual label",
        title="Random Forest — Official Test Confusion Matrix",
    )
    # Use white text on dark squares and black text on light ones
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                format(matrix[row, column], ","),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Draw the ROC curve (true positive rate vs false positive rate) and save it
def save_roc_plot(y_true, probabilities, output_path):
    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_true, probabilities
    )
    auc_value = roc_auc_score(y_true, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(false_positive_rate, true_positive_rate, label=f"ROC-AUC = {auc_value:.4f}")
    # dashed diagonal line = a model that guesses randomly
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Random Forest — Official Test ROC Curve",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Draw the precision-recall curve and save it
def save_pr_plot(y_true, probabilities, output_path):
    precision_values, recall_values, _ = precision_recall_curve(
        y_true, probabilities
    )
    average_precision = average_precision_score(y_true, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        recall_values,
        precision_values,
        label=f"PR-AUC (Average Precision) = {average_precision:.4f}",
    )
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Random Forest — Official Test Precision-Recall Curve",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Read the training time that train.py saved; NaN if the file isn't there
def load_training_time():
    path = RESULTS_DIR / "final_training_time.json"
    if not path.exists():
        return float("nan")
    with open(path, encoding="utf-8") as file:
        return json.load(file)["Training_Time"]


# For each attack category: how many attacks there were, how many were caught, and the recall
def calculate_category_recall(categories, y_true, predictions):
    results = pd.DataFrame(
        {
            "attack_cat": categories.reset_index(drop=True),
            "actual": np.asarray(y_true),
            "predicted": np.asarray(predictions),
        }
    )
    # Keep actual attacks only
    results = results[results["actual"] == 1]

    summary = (
        results.groupby("attack_cat")
        .agg(
            Total_Attacks=("actual", "count"),
            Detected_Attacks=("predicted", "sum"),
        )
        .reset_index()
    )
    # Missed = total - detected, recall = detected / total (same column names as the notebook)
    summary = summary.assign(
        Missed_Attacks=summary["Total_Attacks"] - summary["Detected_Attacks"],
        Recall=summary["Detected_Attacks"] / summary["Total_Attacks"],
    )
    return summary.sort_values("Recall")


# Load the saved model, test it on the official test set, and save all results
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Stop early if the test data or the trained model is missing (run train.py first)
    for required_path in [TEST_PATH, MODEL_PATH]:
        if not required_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {required_path}"
            )

    print("Loading saved model and official test dataset...")
    model = joblib.load(MODEL_PATH)
    test_data = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    X_test, y_test, test_categories = prepare_dataset(test_data)

    print("Generating official test predictions...")
    # Predicted labels and the probability of being an attack
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Confusion matrix, unpacked into its four values
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    # zero_division=0 avoids an error if a class is never predicted
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        # FPR = share of normal traffic wrongly flagged as an attack
        "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "PR_AUC": average_precision_score(y_test, y_prob),
        # Training time comes from train.py (empty if train.py hasn't saved it)
        "Training_Time": load_training_time(),
    }

    # Save the metrics and the confusion matrix as CSV files
    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "final_test_metrics.csv", index=False
    )
    pd.DataFrame(
        matrix,
        index=["Actual_Normal", "Actual_Attack"],
        columns=["Predicted_Normal", "Predicted_Attack"],
    ).to_csv(RESULTS_DIR / "final_confusion_matrix.csv")

    # Precision, recall and F1 for each class, saved as a table
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / "final_classification_report.csv"
    )

    # Save every test prediction next to its id, true label and attack category
    predictions = pd.DataFrame(
        {
            "id": test_data["id"].values,
            "actual": np.asarray(y_test),
            "predicted": y_pred,
            "attack_probability": y_prob,
            "attack_cat": np.asarray(test_categories),
        }
    )
    predictions.to_csv(
        RESULTS_DIR / "final_test_predictions.csv", index=False
    )

    # Recall for each attack category
    category_results = calculate_category_recall(
        test_categories, y_test, y_pred
    )
    category_results.to_csv(
        RESULTS_DIR / "final_test_per_category_recall.csv", index=False
    )

    # Save the three plots
    save_confusion_matrix_plot(
        matrix, RESULTS_DIR / "final_test_confusion_matrix.png"
    )
    save_roc_plot(
        y_test, y_prob, RESULTS_DIR / "final_test_roc_curve.png"
    )
    save_pr_plot(
        y_test, y_prob, RESULTS_DIR / "final_test_pr_curve.png"
    )

    # Model-specific built-in Random Forest feature importance.
    fitted_preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    # Feature names after one-hot encoding, matched with the forest's importance scores
    feature_names = fitted_preprocessor.get_feature_names_out()

    importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": classifier.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    importance.to_csv(
        RESULTS_DIR / "random_forest_feature_importance.csv", index=False
    )

    # Print the results: floats with 6 decimals, counts as whole numbers
    print("\nOfficial test metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}" if isinstance(value, float) else f"{metric}: {value}")

    print("\nPer-category recall:")
    print(category_results.to_string(index=False))

    # Common, model-agnostic permutation importance:
    # use a validation split from the official training data, not the test set.
    if RUN_PERMUTATION_IMPORTANCE:
        if not TRAIN_PATH.exists():
            raise FileNotFoundError(
                f"Training dataset required for validation permutation importance: {TRAIN_PATH}"
            )

        print("\nPreparing validation data for permutation importance...")
        training_data = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
        X, y, _ = prepare_dataset(training_data)

        # Same 80/20 split as the notebook; stratify keeps the attack/normal ratio the same in both parts
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        # Fit a separate copy on the training portion only.
        permutation_model = clone(model)
        print("Fitting model on training split for permutation importance...")
        permutation_model.fit(X_train, y_train)

        print(
            f"Calculating permutation importance "
            f"({PERMUTATION_REPEATS} repeats; validation set)..."
        )
        start_time = time.time()
        # Shuffle one feature at a time and measure how much the F1-score drops
        permutation = permutation_importance(
            permutation_model,
            X_val,
            y_val,
            scoring="f1",
            n_repeats=PERMUTATION_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        elapsed = time.time() - start_time

        # Table of the average drop per feature, most important first
        permutation_results = pd.DataFrame(
            {
                "Feature": X_val.columns,
                "Importance_Mean": permutation.importances_mean,
                "Importance_Std": permutation.importances_std,
            }
        ).sort_values("Importance_Mean", ascending=False)

        permutation_results.to_csv(
            RESULTS_DIR / "random_forest_permutation_importance.csv",
            index=False,
        )

        print(f"Permutation importance completed in {elapsed:.2f} seconds.")
        print("\nTop 10 permutation-importance features:")
        print(permutation_results.head(10).to_string(index=False))

    print("\nEvaluation complete. Results saved in:")
    print(RESULTS_DIR)


# Only run main() when this file is run directly, not when it's imported
if __name__ == "__main__":
    main()
