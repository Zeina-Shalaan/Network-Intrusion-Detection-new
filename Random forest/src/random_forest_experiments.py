
#Reads raw CSVs from the central data/raw/ folder and saves outputs inside Random forest/
import matplotlib
matplotlib.use("Agg")


def display(obj):
    """Fallback replacement for Jupyter display() when run as a script."""
    print(obj)


# --- Section (cell 0) ---
# 1. Imports and reproducability


# %% Cell 1

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

#evalmatrix , calculates how well the model detects attacks 
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from sklearn.inspection import permutation_importance

RANDOM_STATE = 42

MODEL_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = MODEL_ROOT / "results"  # path to save results of the model
MODEL_DIR = MODEL_ROOT / "saved_model"  # path to save the trained model

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Environment ready.")


# --- Section (cell 2) ---
# 2. Load the training dataset


# %% Cell 3

DATA_DIR = MODEL_ROOT.parent / "data" / "raw"
train_path = DATA_DIR / "UNSW_NB15_training-set.csv"

train = pd.read_csv(train_path, encoding="utf-8-sig")

print("Training dataset shape:", train.shape)
print("Dataset loaded successfully.")


# --- Section (cell 4) ---
# 3. Prepare features and target


# %% Cell 5

# Preserve attack categories for later analysis
train_attack_cat = train["attack_cat"].astype(str).str.strip()

"""because our model is performing binary classification , not multiclass classiication, we will 
use the og attack catg later to invesigate which attacks the model struggles to detect"""

# Binary target: 0 = Normal, 1 = Attack
y = train["label"]  # y , prediction hope

# Exclude identifier, attack category, and target from model inputs
#info given to the model 
X = train.drop(columns=["id", "attack_cat", "label"])

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Attack categories:", train_attack_cat.nunique())
print("\nTarget distribution:")
print(y.value_counts())


# --- Section (cell 6) ---
# 4. training and validation split


# %% Cell 7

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


# --- Section (cell 8) ---
# 5. Preprocessing pipline


# %% Cell 9

categorical_features = ["proto", "service", "state"]

#need to convert this into numerical 
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            #name of transformation
            "categorical",
            OneHotEncoder(handle_unknown="ignore"), #converts cat into seperate binary cols
            categorical_features #ignore what wasnt seen in training data
        ),
        (
            "numerical",
            "passthrough", #keep numerical vals as they are 
            numerical_features  #on 39 cols
        )
    ]
)

print("Categorical features:", categorical_features)
print("Number of numerical features:", len(numerical_features))


# --- Section (cell 10) ---
# 6. Training the baseline of the Random forest


# %% Cell 11
#used as refrence when comparing diffrent hyperparameter settings 
baseline_model = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)), #fresj unfitte copy of the transformer 
        ("classifier", RandomForestClassifier(
            n_estimators=100, #num of decision trees in the forest
            max_depth=None, # no limit on depth of trees
            min_samples_leaf=1, # min leaf nodes is 1
            max_features="sqrt", #num of features to  consider 
            class_weight=None,  #no class weight 
            random_state=RANDOM_STATE, #
            n_jobs=-1
        ))
    ]
)
#train the pipeline , records starting time 
start_time = time.time()

#fits the one hot encoder using X_train
baseline_model.fit(X_train, y_train)

baseline_training_time = time.time() - start_time

print("Baseline training completed.")
print("Training time:", round(baseline_training_time, 2), "seconds")


# --- Section (cell 12) ---
# 7. Evaluate basline model


# %% Cell 13
#generates predicitions 
y_val_pred = baseline_model.predict(X_val) #gives the final class
y_val_prob = baseline_model.predict_proba(X_val)[:, 1] #gets predicted probability of the positive class 

#claculates the cinfusion matrix 
baseline_cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1])

#compares actual labels against the predicted labels 
tn, fp, fn, tp = baseline_cm.ravel() #ravel turns 2x2 matrix into the 4 valuses of confusion matrix 

baseline_metrics = {
    "Accuracy": accuracy_score(y_val, y_val_pred),#correct predictions 
    "Precision": precision_score(y_val, y_val_pred, pos_label=1), # records of predicted as attacks
    "Recall": recall_score(y_val, y_val_pred, pos_label=1),#true positive rate
    "F1": f1_score(y_val, y_val_pred, pos_label=1), #balance between precision and recall
    "FPR": fp / (fp + tn), #false positive rate
    "ROC_AUC": roc_auc_score(y_val, y_val_prob), #how well the model seperates the 2 classes across thresholds 
    "PR_AUC": average_precision_score(y_val, y_val_prob), #how precison and recall are balanced 
    "Training_Time": baseline_training_time
}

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


# --- Section (cell 14) ---
# 8. Plot the baseline eval


# %% Cell 15
                        # r, c , width and height
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Confusion matrix
axes[0].imshow(baseline_cm)
axes[0].set_title("Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
axes[0].set_xticks([0, 1], ["Normal", "Attack"])
axes[0].set_yticks([0, 1], ["Normal", "Attack"])

for i in range(2):
    for j in range(2):
        axes[0].text(j, i, baseline_cm[i, j],
                     ha="center", va="center")

# ROC curve
RocCurveDisplay.from_predictions(
    y_val, y_val_prob, ax=axes[1]
)
axes[1].set_title("ROC Curve")

# Precision-Recall curve, shows how precison changes as recall changes 
PrecisionRecallDisplay.from_predictions(
    y_val, y_val_prob, ax=axes[2]
)
axes[2].set_title("Precision-Recall Curve")

plt.tight_layout()
plt.close()


# --- Section (cell 16) ---
# CONFUSION MATRIX
# [[10341   859]
#  [  553 23316]]   
#  - 553 attacks were missed and classified as normal.
# - 859 normal records were falsely flagged as attacks.


# --- Section (cell 17) ---
# 9. run hyperparameter experinents


# %% Cell 18
#each dictionary represents one model configeration 
experiments = [
    {#original 
        "name": "Baseline",
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None
    },
    {#more trees 
        "name": "More Trees",
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None
    },
    {#increased depth of tree 
        "name": "Depth 20",
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None
    },
    {
        "name": "Depth 30",
        "n_estimators": 100,
        "max_depth": 30,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None
    },
    { # 2 nodes in leaf 
        "name": "Leaf 2",
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": None
    },
    {
        "name": "Leaf 4",
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": None
    },
    { # max features 0.5
        "name": "Max Features 0.5",
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 0.5,
        "class_weight": None
    },
    { #Automatically adjusts class weights according to class frequencies.
        "name": "Balanced Weight",
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced"
    }
]


# %% Cell 19

experiment_results = []
#empty list to store the results 
for config in experiments:
    print("Running:", config["name"])
#builds new pipeline for the current config , take from config instead of being written as fixed values 
    model = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                n_estimators=config["n_estimators"],
                max_depth=config["max_depth"],
                min_samples_leaf=config["min_samples_leaf"],
                max_features=config["max_features"],
                class_weight=config["class_weight"],
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]
    )
#fresh transforemer each time 
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]
#generates predicted classes and predicted probabilities of attack
    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    experiment_results.append({
        "Experiment": config["name"],
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions),
        "Recall": recall_score(y_val, predictions),
        "F1": f1_score(y_val, predictions),
        "FPR": fp / (fp + tn),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "PR_AUC": average_precision_score(y_val, probabilities),
        "Training_Time": training_time
    })

experiment_df = pd.DataFrame(experiment_results)

experiment_df


# %% Cell 20

experiment_df.to_csv(
    RESULTS_DIR / "random_forest_experiments.csv",
    index=False
)

print("Experiment results saved.")


# --- Section (cell 21) ---
# 10. built-in features importance


# %% Cell 22

#extract random forest features 
# Pull the trained Random Forest out of the pipeline
rf_classifier = baseline_model.named_steps["classifier"]

# Get the column names after preprocessing (one-hot encoding creates new columns)
feature_names = (
    baseline_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

# Put each feature next to its importance score in a table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_classifier.feature_importances_
})

# Sort so the most important features come first
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Show the 10 most important features
print("Top 10 important features:")
display(importance_df.head(10))


# %% Cell 23

# Take the top 10 and sort them ascending so the biggest bar ends up at the top of the chart
top_features = importance_df.head(10).sort_values(
    by="Importance"
)

# Draw a horizontal bar chart of the importance scores
plt.figure(figsize=(10, 6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Feature Importance")
plt.title("Random Forest — Top 10 Features")
plt.tight_layout()
plt.close()


# %% Cell 24

# Save the full feature importance table to a CSV file
importance_df.to_csv(
    RESULTS_DIR / "random_forest_feature_importance.csv",
    index=False
)


# --- Section (cell 25) ---
# 11. Permutation


# %% Cell 26

# Permutation importance: shuffle one feature at a time and see how much the F1-score drops.
# A big drop means the model really depends on that feature.
permutation_result = permutation_importance(
    baseline_model,
    X_val,
    y_val,
    scoring="f1",
    # shuffle each feature 5 times and average the results
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

# Build a table with the average drop and its standard deviation for each feature
permutation_df = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance_Mean": permutation_result.importances_mean,
    "Importance_Std": permutation_result.importances_std
})

# Sort from most to least important
permutation_df = permutation_df.sort_values(
    by="Importance_Mean",
    ascending=False
)

# Show the top 10
display(permutation_df.head(10))


# %% Cell 27
# Take the top 10 and sort ascending so the most important bar is at the top
top_10_permutation = permutation_df.head(10).sort_values(
    by="Importance_Mean",
    ascending=True
)

# Horizontal bar chart; the error bars (xerr) show how much the result varied between repeats
plt.figure(figsize=(10, 6))

plt.barh(
    top_10_permutation["Feature"],
    top_10_permutation["Importance_Mean"],
    xerr=top_10_permutation["Importance_Std"]
)

plt.xlabel("Mean decrease in Attack F1-score")
plt.ylabel("Feature")
plt.title("Top 10 Random Forest Permutation Importance")
plt.tight_layout()
plt.close()


# %% Cell 28

# Save the permutation importance results to a CSV file
permutation_df.to_csv(
    RESULTS_DIR / "random_forest_permutation_importance.csv",
    index=False
)

print("Permutation importance saved.")


# --- Section (cell 29) ---
# 12. Save baseline model


# %% Cell 30

# Save the trained baseline pipeline to disk so it can be reused without retraining
joblib.dump(
    baseline_model,
    MODEL_DIR / "random_forest_baseline.joblib"
)

print("Baseline model saved successfully.")


# --- Section (cell 31) ---
# 13. RQ3 : Rare attack detection


# %% Cell 32
# Build a table with the attack category, true label and baseline prediction of each validation record
category_results = pd.DataFrame({
    "attack_cat": attack_cat_val.values,
    "actual": y_val.values,
    "predicted": y_val_pred
})

# Keep actual attacks only
category_results = category_results[category_results["actual"] == 1]

# For each attack category, count the attacks and how many the model caught
# (predicted is 1 for a caught attack, so summing it counts the detections)
category_summary = (
    category_results.groupby("attack_cat")
    .agg(
        Total_Attacks=("actual", "count"),
        Detected_Attacks=("predicted", "sum")
    )
    .reset_index()
)

# Missed attacks = total - detected
category_summary["Missed_Attacks"] = (
    category_summary["Total_Attacks"]
    - category_summary["Detected_Attacks"]
)

# Recall = share of attacks in this category that were detected
category_summary["Recall"] = (
    category_summary["Detected_Attacks"]
    / category_summary["Total_Attacks"]
)

# Put the weakest categories at the top
category_summary = category_summary.sort_values("Recall")

display(category_summary)

# Save results
category_summary.to_csv(
    RESULTS_DIR / "baseline_per_category_recall.csv",
    index=False
)


# --- Section (cell 33) ---
# Main finding for RQ3: The baseline model performs very well overall, but its detection performance is weaker for Fuzzers and Analysis. In particular, Fuzzers account for 493 of the 553 missed attacks, making them the main weakness to investigate.


# --- Section (cell 34) ---
# 14. Class weighting experiment


# --- Section (cell 35) ---
# Training a second Random forest using class_weight="balanced" .
# The rest is identical to the baseline


# %% Cell 36
# Create Random Forest with balanced class weights
balanced_model = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            # the only change from the baseline: give the smaller class more weight
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]
)

# Train and measure training time
start_time = time.time()

balanced_model.fit(X_train, y_train)

balanced_training_time = time.time() - start_time

print(f"Balanced model training time: {balanced_training_time:.2f} seconds")


# %% Cell 37
#evaluate the balanced model
# Generate predictions
balanced_y_pred = balanced_model.predict(X_val)
# Probability of class 1 (attack) for each record
balanced_y_prob = balanced_model.predict_proba(X_val)[:, 1]

# Calculate confusion matrix
balanced_cm = confusion_matrix(
    y_val,
    balanced_y_pred,
    labels=[0, 1]
)

# Unpack the four values of the confusion matrix
tn, fp, fn, tp = balanced_cm.ravel()

# Calculate evaluation metrics
balanced_metrics = {
    "Accuracy": accuracy_score(y_val, balanced_y_pred),
    "Precision": precision_score(y_val, balanced_y_pred),
    "Recall": recall_score(y_val, balanced_y_pred),
    "F1": f1_score(y_val, balanced_y_pred),
    "FPR": fp / (fp + tn),
    "ROC_AUC": roc_auc_score(y_val, balanced_y_prob),
    "PR_AUC": average_precision_score(y_val, balanced_y_prob),
    "Training_Time": balanced_training_time
}

# Display results
print("Balanced Random Forest - Validation Results")
print("--------------------------------------------")

for metric, value in balanced_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nConfusion Matrix:")
print(balanced_cm)

print("\nClassification Report:")
print(classification_report(
    y_val,
    balanced_y_pred,
    target_names=["Normal", "Attack"]
))


# --- Section (cell 38) ---
# Initial conclusion: Balanced weighting did not improve overall attack detection. But we cannot finish RQ3 yet: we need to check whether it helped the weaker categories, particularly Fuzzers and Analysis.


# %% Cell 39
# Create results for the balanced model
balanced_category_results = pd.DataFrame({
    "attack_cat": attack_cat_val.values,
    "actual": y_val.values,
    "predicted": balanced_y_pred
})

# Keep actual attacks only
balanced_category_results = balanced_category_results[
    balanced_category_results["actual"] == 1
]

# Calculate recall for each attack category
balanced_category_recall = (
    balanced_category_results.groupby("attack_cat")
    .apply(
        # share of attacks in this category that were predicted as attack
        lambda group: (group["predicted"] == 1).mean(),
        include_groups=False
    )
    .reset_index(name="Balanced_Recall")
)

# Compare baseline and balanced recall
category_comparison = category_summary[
    ["attack_cat", "Total_Attacks", "Recall"]
].rename(columns={"Recall": "Baseline_Recall"})

# Join the two recall columns on attack category
category_comparison = category_comparison.merge(
    balanced_category_recall,
    on="attack_cat"
)

# Positive = balanced model did better, negative = worse
category_comparison["Recall_Change"] = (
    category_comparison["Balanced_Recall"]
    - category_comparison["Baseline_Recall"]
)

# Biggest drops first
category_comparison = category_comparison.sort_values(
    "Recall_Change"
)

display(category_comparison)

# Save comparison
category_comparison.to_csv(
    RESULTS_DIR / "class_weighting_category_comparison.csv",
    index=False
)


# --- Section (cell 40) ---
# Attack category	Change in recall	Result
# Fuzzers	-0.272 percentage points	Worse
# Exploits	-0.046 percentage points	Slightly worse
# Analysis	+0.474 percentage points	Improved
# Backdoor	+0.319 percentage points	Improved
# Remaining categories	0	Unchanged
#
# What can we conclude?
# 1. Analysis improved slightly, from 92.42% to 92.89%.
# 2. Backdoor improved slightly, from 99.68% to 100%.
# 3. Fuzzers became slightly worse, from 86.58% to 86.31%.
# 4. Most other categories were unaffected.
# The important finding is that class_weight="balanced" did not solve the weaker attack-category detection problem.


# --- Section (cell 41) ---
# -------------------------


# --- Section (cell 42) ---
# 15. Attack-category-based sample weighting


# %% Cell 43
# Start with a weight of 1 for every training record
sample_weights = pd.Series(1.0, index=X_train.index)

# Select actual attack records
attack_mask = y_train == 1

# Count the training samples in each attack category
category_counts = attack_cat_train[attack_mask].value_counts()

# Calculate inverse-frequency weights for attack categories
number_of_attack_categories = len(category_counts)
total_attack_samples = category_counts.sum()

# Rare categories get a bigger weight, common ones a smaller weight
category_weights = (
    total_attack_samples /
    (number_of_attack_categories * category_counts)
)

# Assign the calculated weights to attack records
sample_weights.loc[attack_mask] = (
    attack_cat_train.loc[attack_mask]
    .map(category_weights)
)

# Display the weights
print("Attack category weights:")
print(category_weights.sort_values(ascending=False))

print("\nSample weight summary:")
print(sample_weights.describe())


# %% Cell 44
# Same settings as the baseline; the difference is the sample weights passed during training
category_weighted_model = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]
)

# Train the model and time it
start_time = time.time()

category_weighted_model.fit(
    X_train,
    y_train,
    # 'classifier__' sends the weights to the Random Forest step inside the pipeline
    classifier__sample_weight=sample_weights
)

category_weighted_training_time = time.time() - start_time

print(f"Category-weighted training time: {category_weighted_training_time:.2f} seconds")


# %% Cell 45
# Predict labels and attack probabilities on the validation set
category_weighted_pred = category_weighted_model.predict(X_val)
category_weighted_prob = category_weighted_model.predict_proba(X_val)[:, 1]

# Build the confusion matrix and unpack its four values
category_weighted_cm = confusion_matrix(
    y_val, category_weighted_pred, labels=[0, 1]
)

tn, fp, fn, tp = category_weighted_cm.ravel()

# Same evaluation metrics as the other models so they can be compared
category_weighted_metrics = {
    "Accuracy": accuracy_score(y_val, category_weighted_pred),
    "Precision": precision_score(y_val, category_weighted_pred),
    "Recall": recall_score(y_val, category_weighted_pred),
    "F1": f1_score(y_val, category_weighted_pred),
    "FPR": fp / (fp + tn),
    "ROC_AUC": roc_auc_score(y_val, category_weighted_prob),
    "PR_AUC": average_precision_score(y_val, category_weighted_prob),
    "Training_Time": category_weighted_training_time
}

# Print the results
print("Category-weighted validation metrics:")
for metric, value in category_weighted_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nConfusion Matrix:")
print(category_weighted_cm)


# %% Cell 46
# Build validation results for the category-weighted model
category_weighted_results = pd.DataFrame({
    "attack_cat": attack_cat_val.values,
    "actual": y_val.values,
    "predicted": category_weighted_pred
})

# Keep actual attack records only
category_weighted_results = category_weighted_results[
    category_weighted_results["actual"] == 1
]

# Calculate recall for each attack category
category_weighted_recall = (
    category_weighted_results.groupby("attack_cat")
    .apply(
        lambda group: (group["predicted"] == 1).mean(),
        include_groups=False
    )
    .reset_index(name="Category_Weighted_Recall")
)

# Compare with baseline recall
category_weighting_comparison = category_summary[
    ["attack_cat", "Recall"]
].merge(
    category_weighted_recall,
    on="attack_cat"
)

# Rename to make clear which column is the baseline
category_weighting_comparison = category_weighting_comparison.rename(
    columns={"Recall": "Baseline_Recall"}
)

# How much recall changed compared with the baseline
category_weighting_comparison["Recall_Change"] = (
    category_weighting_comparison["Category_Weighted_Recall"]
    - category_weighting_comparison["Baseline_Recall"]
)

# Weakest baseline categories first
category_weighting_comparison = category_weighting_comparison.sort_values(
    "Baseline_Recall"
)

display(category_weighting_comparison)

# Save the comparison table
category_weighting_comparison.to_csv(
    RESULTS_DIR / "category_weighting_comparison.csv",
    index=False
)


# --- Section (cell 47) ---
# Category-based weighting did not solve the rare-category detection problem. It slightly improved Analysis recall, but did not consistently improve rare attacks and reduced overall performance compared with the baseline.


# %% Cell 48
# Turn the metrics dictionary into a one-row table and save it as CSV
category_weighted_metrics_df = pd.DataFrame(
    [category_weighted_metrics]
)

category_weighted_metrics_df.to_csv(
    RESULTS_DIR / "category_weighted_metrics.csv",
    index=False
)

print("Category-weighted metrics saved successfully.")


# --- Section (cell 49) ---
# 16. Random forest hyperparameters


# %% Cell 50
# Try different numbers of trees and keep the results in this list
n_estimators_results = []

# Train one model for each number of trees
for n in [100, 200, 300]:

    # Same setup as the baseline, only n_estimators changes
    model = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                n_estimators=n,
                max_depth=None,
                min_samples_leaf=1,
                max_features="sqrt",
                class_weight=None,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]
    )

    # Train and time the model
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    # Predict on the validation set
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    # Save the scores for this setting
    n_estimators_results.append({
        "n_estimators": n,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions),
        "Recall": recall_score(y_val, predictions),
        "F1": f1_score(y_val, predictions),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "PR_AUC": average_precision_score(y_val, probabilities),
        "Training_Time": training_time
    })

# Turn the results into a table to compare them
n_estimators_comparison = pd.DataFrame(n_estimators_results)

display(n_estimators_comparison)


# %% Cell 51
# Save the comparison to CSV
n_estimators_comparison.to_csv(
    RESULTS_DIR / "n_estimators_comparison.csv",
    index=False
)

print("Number of estimators comparison saved.")


# %% Cell 52
# Try different maximum tree depths (None = trees keep growing until the leaves are pure)
# n_estimators is now fixed at 200
max_depth_results = []

for depth in [None, 10, 20, 30]:

    # Only max_depth changes between runs
    model = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                max_depth=depth,
                min_samples_leaf=1,
                max_features="sqrt",
                class_weight=None,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]
    )

    # Train and time the model
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    # Predict on the validation set
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    # Save the scores; depth is stored as text so None shows up in the table
    max_depth_results.append({
        "max_depth": str(depth),
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions),
        "Recall": recall_score(y_val, predictions),
        "F1": f1_score(y_val, predictions),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "PR_AUC": average_precision_score(y_val, probabilities),
        "Training_Time": training_time
    })

# Turn the results into a table to compare them
max_depth_comparison = pd.DataFrame(max_depth_results)

display(max_depth_comparison)


# %% Cell 53
# Try different minimum numbers of samples per leaf
# (bigger values make simpler trees that are less likely to overfit)
min_leaf_results = []

for leaf in [1, 2, 4, 8]:

    # Only min_samples_leaf changes between runs
    model = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=leaf,
                max_features="sqrt",
                class_weight=None,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]
    )

    # Train and time the model
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    # Predict on the validation set
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    # Save the scores for this setting
    min_leaf_results.append({
        "min_samples_leaf": leaf,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions),
        "Recall": recall_score(y_val, predictions),
        "F1": f1_score(y_val, predictions),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "PR_AUC": average_precision_score(y_val, probabilities),
        "Training_Time": training_time
    })

# Turn the results into a table to compare them
min_leaf_comparison = pd.DataFrame(min_leaf_results)
display(min_leaf_comparison)


# %% Cell 54
# Try how many features each split may look at:
# sqrt and log2 use a small random subset, None uses all features
max_features_results = []

for features in ["sqrt", "log2", None]:

    # Only max_features changes between runs
    model = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=1,
                max_features=features,
                class_weight=None,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]
    )

    # Train and time the model
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    # Predict on the validation set
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    # Save the scores; stored as text so None shows up in the table
    max_features_results.append({
        "max_features": str(features),
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions),
        "Recall": recall_score(y_val, predictions),
        "F1": f1_score(y_val, predictions),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "PR_AUC": average_precision_score(y_val, probabilities),
        "Training_Time": training_time
    })

# Turn the results into a table to compare them
max_features_comparison = pd.DataFrame(max_features_results)
display(max_features_comparison)


# --- Section (cell 55) ---
# 17. Final selection


# --- Section (cell 56) ---
# | Parameter | Selected value |
# |--------|--------|
# | `n_estimators` | 200 |
# | `max_depth` | None |
# | `min_samples_leaf` | 1 |
# | `max_features` | sqrt |
# | `class_weight` | None |
# | `random_state` | 42 |


# --- Section (cell 57) ---
# 18. Threshold tuning (validation set)
#
# The model labels a record as an attack when its attack probability is above 0.5 (the default threshold).
# Here we try other thresholds on the **validation set only** and pick the one with the best F1-score.
# The test set is not used for this choice, so the final test results stay fair.


# %% Cell 58
# Train the selected configuration (200 trees) on the training split only
threshold_model = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]
)

threshold_model.fit(X_train, y_train)

# Attack probability for every validation record
val_prob = threshold_model.predict_proba(X_val)[:, 1]

# Try thresholds from 0.05 to 0.95 and score each one
threshold_results = []

for threshold in np.arange(0.05, 0.96, 0.05):
    # Records with a probability above the threshold are labelled as attacks
    val_pred = (val_prob > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_val, val_pred, labels=[0, 1]).ravel()

    threshold_results.append({
        "Threshold": round(threshold, 2),
        "Precision": precision_score(y_val, val_pred, zero_division=0),
        "Recall": recall_score(y_val, val_pred),
        "F1": f1_score(y_val, val_pred),
        "FPR": fp / (fp + tn),
        "Missed_Attacks": fn,
        "False_Alarms": fp
    })

threshold_df = pd.DataFrame(threshold_results)
display(threshold_df)

# Save the full table
threshold_df.to_csv(
    RESULTS_DIR / "threshold_tuning_validation.csv",
    index=False
)


# %% Cell 59
# Pick the threshold with the highest F1-score on the validation set
best_threshold = threshold_df.loc[threshold_df["F1"].idxmax(), "Threshold"]

print("Best threshold (highest validation F1):", best_threshold)

# Show the default and the best threshold next to each other
print("\nDefault (0.5) vs best threshold on the validation set:")
display(threshold_df[threshold_df["Threshold"].isin([0.5, best_threshold])])


# %% Cell 60
# Plot how precision, recall and F1 change as the threshold moves
plt.figure(figsize=(10, 6))

plt.plot(threshold_df["Threshold"], threshold_df["Precision"], label="Precision")
plt.plot(threshold_df["Threshold"], threshold_df["Recall"], label="Recall")
plt.plot(threshold_df["Threshold"], threshold_df["F1"], label="F1")

# Dashed line = default threshold, solid line = chosen threshold
plt.axvline(0.5, color="gray", linestyle="--", label="Default (0.5)")
plt.axvline(best_threshold, color="red", label=f"Best ({best_threshold})")

plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Random Forest - Threshold Tuning (Validation Set)")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "threshold_tuning_validation.png", dpi=300)
plt.close()


# --- Section (cell 61) ---
# **Result:** the highest validation F1 is at the default threshold of 0.5, so 0.5 is kept.
# F1 is almost flat between 0.40 and 0.55 (about 0.969 to 0.971), so moving the threshold mostly trades one type of error for the other:
# - Lower threshold (e.g. 0.30): missed attacks drop from 535 to 129, but false alarms rise from 866 to 1,573.
# - Higher threshold (e.g. 0.70): false alarms drop to 388, but missed attacks rise to 1,344.


# --- Section (cell 62) ---
# 19. Final model training


# %% Cell 63
# Load the official test dataset
test_path = DATA_DIR / "UNSW_NB15_testing-set.csv"
test = pd.read_csv(test_path, encoding="utf-8-sig")

# Separate target, attack categories, and input features
y_test = test["label"]
# .str.strip() removes extra spaces around the category names
test_attack_cat = test["attack_cat"].astype(str).str.strip()

X_test = test.drop(columns=["id", "attack_cat", "label"])

# Verify dataset dimensions
print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)
print("Attack categories:", test_attack_cat.shape)


# %% Cell 64
# Final model with the selected hyperparameters (200 trees, the rest same as the baseline)
final_model = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]
)

# Train on all the training data (X, y), not just the training split, and time it
start_time = time.time()

final_model.fit(X, y)

final_training_time = time.time() - start_time

print(f"Final training time: {final_training_time:.2f} seconds")
print("Final model trained successfully.")


# %% Cell 65
# Generate predictions on the official test set
y_test_pred = final_model.predict(X_test)
y_test_prob = final_model.predict_proba(X_test)[:, 1]

# Calculate confusion matrix
final_cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
tn, fp, fn, tp = final_cm.ravel()

# Calculate final metrics
final_metrics = {
    "Accuracy": accuracy_score(y_test, y_test_pred),
    "Precision": precision_score(y_test, y_test_pred),
    "Recall": recall_score(y_test, y_test_pred),
    "F1": f1_score(y_test, y_test_pred),
    "FPR": fp / (fp + tn),
    "ROC_AUC": roc_auc_score(y_test, y_test_prob),
    "PR_AUC": average_precision_score(y_test, y_test_prob),
    "Training_Time": final_training_time
}

# Put the metrics in a one-row table for display and saving
final_metrics_df = pd.DataFrame(
    [final_metrics]
)

display(final_metrics_df)

# Print the confusion matrix and the per-class report
print("Confusion Matrix:")
print(final_cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=["Normal", "Attack"]
))


# %% Cell 66
# Table with the attack category, true label and predicted label of each test record
test_category_results = pd.DataFrame({
    "attack_cat": test_attack_cat.values,
    "actual": y_test.values,
    "predicted": y_test_pred
})

# Keep actual attacks only
test_category_results = test_category_results[
    test_category_results["actual"] == 1
]

# Calculate recall for each attack category
test_category_summary = (
    test_category_results.groupby("attack_cat")
    .agg(
        Total_Attacks=("actual", "count"),
        Detected_Attacks=("predicted", "sum")
    )
    .reset_index()
)

# Attacks the model missed
test_category_summary["Missed_Attacks"] = (
    test_category_summary["Total_Attacks"]
    - test_category_summary["Detected_Attacks"]
)

# Share of attacks detected in each category
test_category_summary["Recall"] = (
    test_category_summary["Detected_Attacks"]
    / test_category_summary["Total_Attacks"]
)

# Weakest categories first
test_category_summary = test_category_summary.sort_values("Recall")

display(test_category_summary)

# Save the per-category results
test_category_summary.to_csv(
    RESULTS_DIR / "final_test_per_category_recall.csv",
    index=False
)


# --- Section (cell 67) ---
# ### RQ3 — Rare Attack Detection: Random Forest
#
# The Random Forest model achieved different detection rates across the nine attack categories on the official test set. Fuzzers was the most difficult category, with a recall of 90.58%, corresponding to 571 missed attacks out of 6,062. Exploits achieved 99.62% recall, while Shellcode achieved 99.47%.
#
# The remaining categories achieved recall values above 99.9%, with Analysis, Backdoor, Generic, and Worms reaching 100%.
#
# However, the perfect recall for rare categories should be interpreted cautiously, particularly for Worms, which contained only 44 test records. The results indicate that the model performs strongly across most categories but has a noticeable weakness in detecting Fuzzers attacks.


# --- Section (cell 68) ---
# 20. Default vs tuned threshold on the test set
#
# The final model is the same; only the cutoff used to turn probabilities into labels changes.


# %% Cell 69
# Apply the threshold chosen on the validation set to the test probabilities
y_test_pred_tuned = (y_test_prob > best_threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred_tuned, labels=[0, 1]).ravel()

tuned_metrics = {
    "Accuracy": accuracy_score(y_test, y_test_pred_tuned),
    "Precision": precision_score(y_test, y_test_pred_tuned),
    "Recall": recall_score(y_test, y_test_pred_tuned),
    "F1": f1_score(y_test, y_test_pred_tuned),
    "FPR": fp / (fp + tn),
    # ROC-AUC and PR-AUC use probabilities, so they don't depend on the threshold
    "ROC_AUC": roc_auc_score(y_test, y_test_prob),
    "PR_AUC": average_precision_score(y_test, y_test_prob),
    "Training_Time": final_training_time
}

# Put the default and tuned results side by side
threshold_comparison = pd.DataFrame(
    [final_metrics, tuned_metrics],
    index=["Default (0.5)", f"Tuned ({best_threshold})"]
)
display(threshold_comparison)

print("Confusion matrix with the tuned threshold:")
print(confusion_matrix(y_test, y_test_pred_tuned, labels=[0, 1]))

threshold_comparison.to_csv(
    RESULTS_DIR / "final_test_threshold_comparison.csv"
)


# %% Cell 70
# Per-category recall with the tuned threshold (attacks only)
tuned_category_results = pd.DataFrame({
    "attack_cat": test_attack_cat.values,
    "actual": y_test.values,
    "predicted": y_test_pred_tuned
})
tuned_category_results = tuned_category_results[tuned_category_results["actual"] == 1]

tuned_category_summary = (
    tuned_category_results.groupby("attack_cat")
    .agg(Tuned_Detected=("predicted", "sum"))
    .reset_index()
)

# Compare with the default-threshold results from the table above
threshold_category_comparison = test_category_summary[
    ["attack_cat", "Total_Attacks", "Detected_Attacks", "Recall"]
].rename(columns={
    "Detected_Attacks": "Default_Detected",
    "Recall": "Default_Recall"
}).merge(tuned_category_summary, on="attack_cat")

threshold_category_comparison["Tuned_Recall"] = (
    threshold_category_comparison["Tuned_Detected"]
    / threshold_category_comparison["Total_Attacks"]
)

# Positive = the tuned threshold caught more attacks in this category
threshold_category_comparison["Recall_Change"] = (
    threshold_category_comparison["Tuned_Recall"]
    - threshold_category_comparison["Default_Recall"]
)

threshold_category_comparison = threshold_category_comparison.sort_values("Default_Recall")
display(threshold_category_comparison)

threshold_category_comparison.to_csv(
    RESULTS_DIR / "final_test_threshold_category_comparison.csv",
    index=False
)


# --- Section (cell 71) ---
# **Result:** because the chosen threshold is 0.5, the tuned results are identical to the default results, including per-category recall (Fuzzers stays at 90.58%).
# Threshold tuning therefore does not change the final model.
# Note: the false positive rate on the test set (27.1%) is much higher than on the validation set (7.7%), which suggests the normal traffic in the test set looks different from the training data. A different threshold chosen on validation data cannot fix that.


# %% Cell 72
# Save the complete pipeline (preprocessing + Random Forest)
joblib.dump(
    final_model,
    MODEL_DIR / "random_forest_final.joblib"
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
    RESULTS_DIR / "final_test_predictions.csv",
    index=False
)

# Save final evaluation metrics
final_metrics_df.to_csv(
    RESULTS_DIR / "final_test_metrics.csv",
    index=False
)

# Save confusion matrix
pd.DataFrame(
    final_cm,
    index=["Actual_Normal", "Actual_Attack"],
    columns=["Predicted_Normal", "Predicted_Attack"]
).to_csv(
    RESULTS_DIR / "final_confusion_matrix.csv"
)

print("Final model and evaluation files saved successfully.")

# List where everything was saved
print("\nSaved files:")
print(MODEL_DIR / "random_forest_final.joblib")
print(RESULTS_DIR / "final_test_predictions.csv")
print(RESULTS_DIR / "final_test_metrics.csv")
print(RESULTS_DIR / "final_confusion_matrix.csv")


# %% Cell 73
# 1. Save the detailed classification report
final_classification_report = classification_report(
    y_test,
    y_test_pred,
    target_names=["Normal", "Attack"],
    # return a dictionary instead of text so it can be saved as a table
    output_dict=True
)

pd.DataFrame(final_classification_report).transpose().to_csv(
    RESULTS_DIR / "final_classification_report.csv"
)

# 2. Save the consolidated hyperparameter experiment comparison
experiment_df.to_csv(
    RESULTS_DIR / "random_forest_experiment_comparison.csv",
    index=False
)

print("Classification report and experiment comparison saved successfully.")


# %% Cell 74
from sklearn.metrics import ConfusionMatrixDisplay

# 1. Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))


# Draw the confusion matrix straight from the true and predicted labels
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_test_pred,
    display_labels=["Normal", "Attack"],
    cmap="Blues",
    ax=ax
)

ax.set_title("Random Forest - Final Test Confusion Matrix")
plt.tight_layout()
# Save the plot as a high-resolution image
plt.savefig(RESULTS_DIR / "final_test_confusion_matrix.png", dpi=300)
plt.close()


# 2. ROC Curve
RocCurveDisplay.from_predictions(
    y_test,
    y_test_prob,
    name="Random Forest"
)

plt.title("Random Forest - Final Test ROC Curve")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "final_test_roc_curve.png", dpi=300)
plt.close()


# 3. Precision-Recall Curve
PrecisionRecallDisplay.from_predictions(
    y_test,
    y_test_prob,
    name="Random Forest"
)

plt.title("Random Forest - Final Test Precision-Recall Curve")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "final_test_pr_curve.png", dpi=300)
plt.close()

print("All three final test plots saved successfully.")


# %% Cell 75
import json
import sklearn

# Record the final model settings so the experiment can be reproduced later
final_config = {
    "model": "Random Forest",
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "class_weight": None,
    "random_state": 42,
    "n_jobs": -1,
    "target": "label",
    "positive_class": "Attack (1)",
    "excluded_features": ["id", "attack_cat"],
    "categorical_features": ["proto", "service", "state"],
    "validation_split": 0.2,
    "validation_random_state": 42,
    # saving the library version helps if results differ on another machine
    "scikit_learn_version": sklearn.__version__
}

# Write the settings to a JSON file
with open(RESULTS_DIR / "final_model_configuration.json", "w") as file:
    json.dump(final_config, file, indent=4)

print("Final model configuration saved successfully.")


# %% Cell 76
# Load the saved model back from disk to check the file works
loaded_model = joblib.load(MODEL_DIR / "random_forest_final.joblib")

print("Model loaded successfully.")
print("Pipeline steps:", loaded_model.named_steps.keys())
# Predict the first 5 test records as a quick sanity check
print("Test prediction:", loaded_model.predict(X_test.iloc[:5]))
