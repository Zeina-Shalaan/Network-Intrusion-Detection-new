"""Logistic Regression Full-Train Workflow — Person 1 (Mira Micheal).

Converted from notebooks/logistic_regression_training.ipynb.
Reads raw CSVs from the central data/raw/ folder and saves outputs inside Logistic_Reg/.
"""

import matplotlib
matplotlib.use("Agg")


def display(obj):
    """Fallback replacement for Jupyter display() when run as a script."""
    print(obj)


# --- Section (cell 0) ---
# 1. Imports and reproducibility


# %% Cell 1
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from sklearn.inspection import permutation_importance

RANDOM_STATE = 42

MODEL_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = MODEL_ROOT.parent / "data" / "raw"
RESULTS_DIR = MODEL_ROOT / "results"
MODEL_DIR = MODEL_ROOT / "saved_model"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Environment ready.")


# --- Section (cell 2) ---
# 2. Load the training dataset


# %% Cell 3
train_path = DATA_DIR / "UNSW_NB15_training-set.csv"

train = pd.read_csv(train_path, encoding="utf-8-sig")

print("Training dataset shape:", train.shape)
print("Dataset loaded successfully.")


# --- Section (cell 4) ---
# 3. Prepare features and target


# %% Cell 5
# Preserve attack categories for later analysis
train_attack_cat = train["attack_cat"].astype(str).str.strip()

# Binary target: 0 = Normal, 1 = Attack
y = train["label"]

# Exclude identifier, attack category, and target from model inputs
X = train.drop(columns=["id", "attack_cat", "label"])

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Attack categories:", train_attack_cat.nunique())
print("\nTarget distribution:")
print(y.value_counts())


# --- Section (cell 6) ---
# Note: attacks are the **majority** class here (about 68%), so `class_weight="balanced"` gives attacks *less* weight, not more.


# --- Section (cell 7) ---
# 4. Training and validation split


# %% Cell 8
X_train, X_val, y_train, y_val, attack_cat_train, attack_cat_val = train_test_split(
    X,
    y,
    train_attack_cat,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)

print("\nTraining labels:")
print(y_train.value_counts())

print("\nValidation labels:")
print(y_val.value_counts())


# --- Section (cell 9) ---
# 5. Preprocessing pipeline
#
# Logistic Regression needs the numeric features **scaled**, otherwise large-valued columns (bytes, load) dominate the coefficients and the solver converges badly. Numeric columns go through `StandardScaler`, the three categorical columns through `OneHotEncoder`. The pipeline fits both on the training split only.


# %% Cell 10
categorical_features = ["proto", "service", "state"]

numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

print("Categorical features:", categorical_features)
print("Number of numerical features:", len(numerical_features))


# --- Section (cell 11) ---
# Helper: build a pipeline, train it, and score it on the validation set


# %% Cell 12
def make_model(C=1.0, penalty="l2", class_weight=None):
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", LogisticRegression(
                C=C,
                penalty=penalty,
                class_weight=class_weight,
                solver="liblinear",  # supports both L1 and L2
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]
    )


def evaluate(model, X_eval, y_eval):
    predictions = model.predict(X_eval)
    probabilities = model.predict_proba(X_eval)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_eval, predictions, labels=[0, 1]).ravel()

    metrics = {
        "Accuracy": accuracy_score(y_eval, predictions),
        "Precision": precision_score(y_eval, predictions),
        "Recall": recall_score(y_eval, predictions),
        "F1": f1_score(y_eval, predictions),
        "FPR": fp / (fp + tn),
        "ROC_AUC": roc_auc_score(y_eval, probabilities),
        "PR_AUC": average_precision_score(y_eval, probabilities)
    }
    return metrics, predictions, probabilities


def per_category_recall(predictions, attack_cats, y_true):
    results = pd.DataFrame({
        "attack_cat": attack_cats.values,
        "actual": y_true.values,
        "predicted": predictions
    })
    results = results[results["actual"] == 1]

    summary = (
        results.groupby("attack_cat")
        .agg(
            Total_Attacks=("actual", "count"),
            Detected_Attacks=("predicted", "sum")
        )
        .reset_index()
    )
    summary["Missed_Attacks"] = summary["Total_Attacks"] - summary["Detected_Attacks"]
    summary["Recall"] = summary["Detected_Attacks"] / summary["Total_Attacks"]
    return summary.sort_values("Recall")


# --- Section (cell 13) ---
# 6. Training the baseline Logistic Regression


# %% Cell 14
# sklearn defaults: C=1, L2, no class weighting
baseline_model = make_model(C=1.0, penalty="l2", class_weight=None)

start_time = time.time()

baseline_model.fit(X_train, y_train)

baseline_training_time = time.time() - start_time

print("Baseline training completed.")
print("Training time:", round(baseline_training_time, 2), "seconds")


# --- Section (cell 15) ---
# 7. Evaluate baseline model


# %% Cell 16
baseline_metrics, y_val_pred, y_val_prob = evaluate(baseline_model, X_val, y_val)
baseline_metrics["Training_Time"] = baseline_training_time

baseline_cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1])

print("BASELINE METRICS")
for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nCONFUSION MATRIX")
print(baseline_cm)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_val,
    y_val_pred,
    target_names=["Normal", "Attack"]
))


# --- Section (cell 17) ---
# 8. Plot the baseline evaluation


# %% Cell 18
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Confusion Matrix
ConfusionMatrixDisplay(
    confusion_matrix=baseline_cm,
    display_labels=["Normal", "Attack"]
).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix")

# ROC Curve
RocCurveDisplay.from_predictions(y_val, y_val_prob, ax=axes[1])
axes[1].set_title("ROC Curve")

# Precision-Recall Curve
PrecisionRecallDisplay.from_predictions(y_val, y_val_prob, ax=axes[2])
axes[2].set_title("Precision-Recall Curve")

plt.tight_layout()
plt.close()


# --- Section (cell 19) ---
# RQ3: Rare attack detection (baseline, validation set)


# %% Cell 20
category_summary = per_category_recall(y_val_pred, attack_cat_val, y_val)

display(category_summary)

category_summary.to_csv(
    RESULTS_DIR / "lr_baseline_per_category_recall.csv",
    index=False
)


# --- Section (cell 21) ---
# 9. Hyperparameter experiments
#
# Logistic Regression has three settings worth testing:
# - `C`: the inverse regularisation strength (small C = strong regularisation, simpler model)
# - `penalty`: L2 shrinks every coefficient, L1 can push coefficients to exactly zero (feature selection)
# - `class_weight`: none vs `balanced`
#
# Each model is chosen on **validation PR-AUC**, the same metric used for selection everywhere else in this project.


# %% Cell 22
experiments = []

for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    for penalty in ["l2", "l1"]:
        for class_weight in [None, "balanced"]:
            experiments.append({
                "name": f"C={C}, {penalty}, {class_weight or 'default'}",
                "C": C,
                "penalty": penalty,
                "class_weight": class_weight
            })

print("Number of experiments:", len(experiments))


# %% Cell 23
experiment_results = []

for config in experiments:
    print("Running:", config["name"])

    model = make_model(config["C"], config["penalty"], config["class_weight"])

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    metrics, _, _ = evaluate(model, X_val, y_val)

    coefficients = model.named_steps["classifier"].coef_[0]

    experiment_results.append({
        "Experiment": config["name"],
        "C": config["C"],
        "Penalty": config["penalty"],
        "Class_Weight": config["class_weight"] or "default",
        **metrics,
        "Non_Zero_Coefficients": int(np.sum(coefficients != 0)),
        "Training_Time": training_time
    })

experiment_df = pd.DataFrame(experiment_results).sort_values(
    by="PR_AUC",
    ascending=False
).reset_index(drop=True)

experiment_df


# %% Cell 24
experiment_df.to_csv(
    RESULTS_DIR / "logistic_regression_experiments.csv",
    index=False
)

print("Experiment results saved.")


# --- Section (cell 25) ---
# Effect of C (one line per penalty / class weight)


# %% Cell 26
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for (penalty, class_weight), group in experiment_df.groupby(["Penalty", "Class_Weight"]):
    group = group.sort_values("C")
    label = f"{penalty}, {class_weight}"
    axes[0].plot(group["C"], group["PR_AUC"], marker="o", label=label)
    axes[1].plot(group["C"], group["FPR"], marker="o", label=label)

for ax, metric in zip(axes, ["Validation PR-AUC", "Validation FPR"]):
    ax.set_xscale("log")
    ax.set_xlabel("C (log scale)")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs C")
    ax.legend()

plt.tight_layout()
plt.savefig(RESULTS_DIR / "lr_c_sweep.png", dpi=300)
plt.close()


# --- Section (cell 27) ---
# 10. Select the best configuration


# %% Cell 28
best = experiment_df.iloc[0]

best_C = float(best["C"])
best_penalty = best["Penalty"]
best_class_weight = None if best["Class_Weight"] == "default" else best["Class_Weight"]

print("Best configuration by validation PR-AUC:")
print(best[["C", "Penalty", "Class_Weight", "PR_AUC", "F1", "Recall", "FPR"]])


# --- Section (cell 29) ---
# 11. Class weighting experiment
#
# Train the best configuration twice, once with no class weighting and once with `class_weight="balanced"`, and compare them overall and per attack category.


# %% Cell 30
default_weight_model = make_model(best_C, best_penalty, None)
default_weight_model.fit(X_train, y_train)
default_metrics, default_pred, _ = evaluate(default_weight_model, X_val, y_val)

balanced_model = make_model(best_C, best_penalty, "balanced")
balanced_model.fit(X_train, y_train)
balanced_metrics, balanced_pred, _ = evaluate(balanced_model, X_val, y_val)

weighting_comparison = pd.DataFrame(
    [default_metrics, balanced_metrics],
    index=["Default", "Balanced"]
)

display(weighting_comparison)


# %% Cell 31
default_recall = per_category_recall(default_pred, attack_cat_val, y_val)
balanced_recall = per_category_recall(balanced_pred, attack_cat_val, y_val)

category_comparison = default_recall[["attack_cat", "Total_Attacks", "Recall"]].rename(
    columns={"Recall": "Default_Recall"}
).merge(
    balanced_recall[["attack_cat", "Recall"]].rename(columns={"Recall": "Balanced_Recall"}),
    on="attack_cat"
)

category_comparison["Recall_Change"] = (
    category_comparison["Balanced_Recall"]
    - category_comparison["Default_Recall"]
)

category_comparison = category_comparison.sort_values("Recall_Change")

display(category_comparison)

category_comparison.to_csv(
    RESULTS_DIR / "lr_class_weighting_category_comparison.csv",
    index=False
)


# --- Section (cell 32) ---
# Because attacks are the majority class, `balanced` weighting pushes the model towards predicting Normal. Expect fewer false alarms (lower FPR) and slightly lower attack recall, with the loss concentrated in the attack categories that look most like normal traffic (typically Fuzzers).


# --- Section (cell 33) ---
# 12. Coefficient analysis (Logistic Regression feature importance)


# %% Cell 34
# Fit the selected configuration on the training split for interpretation
best_model = balanced_model if best_class_weight == "balanced" else default_weight_model

lr_classifier = best_model.named_steps["classifier"]

feature_names = (
    best_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficient_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": lr_classifier.coef_[0]
})
coefficient_df["Abs_Coefficient"] = coefficient_df["Coefficient"].abs()

coefficient_df = coefficient_df.sort_values(
    by="Abs_Coefficient",
    ascending=False
).reset_index(drop=True)

print("Top 10 coefficients (positive = pushes towards Attack):")
display(coefficient_df.head(10))

coefficient_df.to_csv(
    RESULTS_DIR / "lr_coefficients.csv",
    index=False
)


# %% Cell 35
top_coefficients = coefficient_df.head(15).sort_values(by="Coefficient")

colors = ["tab:red" if c > 0 else "tab:blue" for c in top_coefficients["Coefficient"]]

plt.figure(figsize=(10, 6))
plt.barh(top_coefficients["Feature"], top_coefficients["Coefficient"], color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Coefficient (red = Attack, blue = Normal)")
plt.title("Logistic Regression - Top 15 Coefficients")
plt.tight_layout()
plt.close()


# --- Section (cell 36) ---
# Caution: at weak regularisation (large C) the one-hot coefficients are not uniquely determined, because each categorical column's dummies always sum to one. Signs and ranking are useful, but don't quote their exact sizes. Permutation importance below does not have this problem.


# --- Section (cell 37) ---
# 13. Permutation importance


# %% Cell 38
# Permutes the raw columns (before encoding), so proto/service/state count as one feature each
permutation_result = permutation_importance(
    best_model,
    X_val,
    y_val,
    scoring="average_precision",
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=1
)

permutation_importance_df = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance_Mean": permutation_result.importances_mean,
    "Importance_Std": permutation_result.importances_std
})

permutation_importance_df = permutation_importance_df.sort_values(
    by="Importance_Mean",
    ascending=False
).reset_index(drop=True)

display(permutation_importance_df.head(10))

permutation_importance_df.to_csv(
    RESULTS_DIR / "lr_permutation_importance.csv",
    index=False
)


# %% Cell 39
top_10_permutation = permutation_importance_df.head(10).sort_values(
    by="Importance_Mean",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_10_permutation["Feature"],
    top_10_permutation["Importance_Mean"],
    xerr=top_10_permutation["Importance_Std"]
)

plt.xlabel("Mean decrease in PR-AUC")
plt.ylabel("Feature")
plt.title("Top 10 Logistic Regression Permutation Importance")
plt.tight_layout()
plt.close()


# --- Section (cell 40) ---
# Final selection


# %% Cell 41
final_params = pd.DataFrame({
    "Parameter": ["C", "penalty", "class_weight", "solver", "max_iter", "random_state"],
    "Selected value": [best_C, best_penalty, str(best_class_weight), "liblinear", 2000, RANDOM_STATE]
})

display(final_params)


# --- Section (cell 42) ---
# 14. Final model training (full training set)


# %% Cell 43
# Load the official test dataset
test_path = DATA_DIR / "UNSW_NB15_testing-set.csv"
test = pd.read_csv(test_path, encoding="utf-8-sig")

# Separate target, attack categories, and input features
y_test = test["label"]
test_attack_cat = test["attack_cat"].astype(str).str.strip()

X_test = test.drop(columns=["id", "attack_cat", "label"])

print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)
print("Attack categories:", test_attack_cat.shape)


# %% Cell 44
final_model = make_model(best_C, best_penalty, best_class_weight)

start_time = time.time()

final_model.fit(X, y)

final_training_time = time.time() - start_time

print(f"Final training time: {final_training_time:.2f} seconds")
print("Final model trained successfully.")


# --- Section (cell 45) ---
# 15. Evaluate on the official test set


# %% Cell 46
final_metrics, y_test_pred, y_test_prob = evaluate(final_model, X_test, y_test)
final_metrics["Training_Time"] = final_training_time

final_cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])

final_metrics_df = pd.DataFrame([final_metrics])

display(final_metrics_df)

print("Confusion Matrix:")
print(final_cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=["Normal", "Attack"]
))


# --- Section (cell 47) ---
# Precision-recall trade-off: moving the decision threshold


# %% Cell 48
threshold_rows = []

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    predictions = (y_test_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    threshold_rows.append({
        "Threshold": threshold,
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1": f1_score(y_test, predictions),
        "FPR": fp / (fp + tn)
    })

threshold_df = pd.DataFrame(threshold_rows)

display(threshold_df)

threshold_df.to_csv(
    RESULTS_DIR / "lr_final_threshold_tradeoff.csv",
    index=False
)


# --- Section (cell 49) ---
# Raising the threshold above 0.5 trades some attack recall for far fewer false alarms. The threshold stays at 0.5 for the reported results; a real deployment would pick it on validation data to fit an agreed false-alarm budget.


# --- Section (cell 50) ---
# RQ3: Per-category recall on the official test set


# %% Cell 51
test_category_summary = per_category_recall(y_test_pred, test_attack_cat, y_test)

display(test_category_summary)

test_category_summary.to_csv(
    RESULTS_DIR / "lr_final_test_per_category_recall.csv",
    index=False
)


# --- Section (cell 52) ---
# 16. Save the final model and evaluation files


# %% Cell 53
# Save the complete pipeline (preprocessing + Logistic Regression)
joblib.dump(
    final_model,
    MODEL_DIR / "logistic_regression_final.joblib"
)

# Save final test predictions
final_predictions = pd.DataFrame({
    "id": test["id"].values,
    "actual": y_test.values,
    "predicted": y_test_pred,
    "attack_probability": y_test_prob,
    "attack_cat": test_attack_cat.values
})

final_predictions.to_csv(
    RESULTS_DIR / "lr_final_test_predictions.csv",
    index=False
)

# Save final evaluation metrics
final_metrics_df.to_csv(
    RESULTS_DIR / "lr_final_test_metrics.csv",
    index=False
)

# Save confusion matrix
pd.DataFrame(
    final_cm,
    index=["Actual_Normal", "Actual_Attack"],
    columns=["Predicted_Normal", "Predicted_Attack"]
).to_csv(
    RESULTS_DIR / "lr_final_confusion_matrix.csv"
)

# Save the detailed classification report
pd.DataFrame(classification_report(
    y_test,
    y_test_pred,
    target_names=["Normal", "Attack"],
    output_dict=True
)).transpose().to_csv(
    RESULTS_DIR / "lr_final_classification_report.csv"
)

print("Final model and evaluation files saved successfully.")


# --- Section (cell 54) ---
# 17. Final test plots


# %% Cell 55
# 1. Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_test_pred,
    display_labels=["Normal", "Attack"],
    cmap="Blues",
    ax=ax
)

ax.set_title("Logistic Regression - Final Test Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "lr_final_test_confusion_matrix.png", dpi=300)
plt.close()


# 2. ROC Curve
RocCurveDisplay.from_predictions(
    y_test,
    y_test_prob,
    name="Logistic Regression"
)

plt.title("Logistic Regression - Final Test ROC Curve")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "lr_final_test_roc_curve.png", dpi=300)
plt.close()


# 3. Precision-Recall Curve
PrecisionRecallDisplay.from_predictions(
    y_test,
    y_test_prob,
    name="Logistic Regression"
)

plt.title("Logistic Regression - Final Test Precision-Recall Curve")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "lr_final_test_pr_curve.png", dpi=300)
plt.close()

print("All three final test plots saved successfully.")


# --- Section (cell 56) ---
# 18. Save the final model configuration


# %% Cell 57
final_config = {
    "model": "Logistic Regression",
    "C": best_C,
    "penalty": best_penalty,
    "class_weight": best_class_weight,
    "solver": "liblinear",
    "max_iter": 2000,
    "random_state": RANDOM_STATE,
    "selection_metric": "validation PR-AUC",
    "decision_threshold": 0.5,
    "target": "label",
    "positive_class": "Attack (1)",
    "excluded_features": ["id", "attack_cat"],
    "categorical_features": categorical_features,
    "scaled_features": "all numerical features (StandardScaler)",
    "validation_split": 0.2,
    "validation_random_state": RANDOM_STATE,
    "scikit_learn_version": sklearn.__version__
}

with open(RESULTS_DIR / "lr_final_model_configuration.json", "w") as file:
    json.dump(final_config, file, indent=4)

print("Final model configuration saved successfully.")


# --- Section (cell 58) ---
# 19. Check that the saved model loads and predicts


# %% Cell 59
loaded_model = joblib.load(MODEL_DIR / "logistic_regression_final.joblib")

print("Model loaded successfully.")
print("Pipeline steps:", loaded_model.named_steps.keys())
print("Test prediction:", loaded_model.predict(X_test.iloc[:5]))
