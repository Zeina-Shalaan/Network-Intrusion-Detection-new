"""Exploratory Data Analysis — Person 2 (Decision Tree, Maya Shalash).

Converted from notebooks/eda.ipynb. Reads raw CSVs from the central data/raw/ folder.
"""

import matplotlib
matplotlib.use("Agg")


def display(obj):
    """Fallback replacement for Jupyter display() when run as a script."""
    print(obj)


# --- Section (cell 0) ---
# # Exploratory Data Analysis (EDA) — UNSW-NB15 (Decision Tree)
#
# **Objective:** Understand the dataset structure, feature types, missing values, duplicates, distributions, outliers, correlations, and class imbalance **before** writing preprocessing code.
#
# **Scientific Rule:** All preprocessing and modeling insights are derived from the **training set**. The official test set is inspected only for structural consistency (matching columns, no unexpected missingness) and remains untouched for tuning.


# --- Section (cell 1) ---
# ## Section 1: Setup, Dimensions, Data Types, Summary Stats, Missingness & Duplicates


# %% Cell 2
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)

# Locate data/raw whether notebook runs from project root or notebooks/
MODEL_ROOT = Path(__file__).resolve().parents[1]
raw_dir = MODEL_ROOT.parent / "data" / "raw"
train_df = pd.read_csv(raw_dir / "UNSW_NB15_training-set.csv")
test_df = pd.read_csv(raw_dir / "UNSW_NB15_testing-set.csv")

print(f"Training shape: {train_df.shape}")
print(f"Testing shape:  {test_df.shape}")
print("Columns match exactly:", list(train_df.columns) == list(test_df.columns))


# %% Cell 3
# Data types overview on training data
print("Training data types count:")
print(train_df.dtypes.value_counts())

cat_cols = train_df.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nCategorical/text columns ({len(cat_cols)}): {cat_cols}")
print(f"Numerical columns ({len(num_cols)}): {len(num_cols)} (includes id and label)")


# %% Cell 4
#checking missing values and duplicate checks
print("Missing values in train:", int(train_df.isnull().sum().sum()))
print("Missing values in test: ", int(test_df.isnull().sum().sum())) 

print("\nExact duplicate rows (with id) — train:", int(train_df.duplicated().sum()))
print("Exact duplicate rows (with id) — test: ", int(test_df.duplicated().sum()))

feature_only_cols = [c for c in train_df.columns if c not in ["id", "label", "attack_cat"]]
print("Duplicate feature rows (excluding id/label/attack_cat) — train:", int(train_df.duplicated(subset=feature_only_cols).sum()))
print("Duplicate feature rows (excluding id/label/attack_cat) — test: ", int(test_df.duplicated(subset=feature_only_cols).sum()))


# %% Cell 5
# Statistical summary of numerical columns withou Id
train_df.drop(columns=["id"]).describe().T[["count", "mean", "std", "min", "50%", "max"]].head(10)


# --- Section (cell 6) ---
# ## Section 2: Target Variable and Attack Category Distribution


# %% Cell 7
# Create a results folder to store the generated plots and analysis outputs.
results_dir = MODEL_ROOT / "results"
results_dir.mkdir(exist_ok=True)

# Count the number of records in each target class
label_counts = train_df["label"].value_counts().sort_index()

# Calculate the percentage of records belonging to each class
label_pct = (label_counts / len(train_df) * 100).round(2)

# Display the class counts and their percentages in a DataFrame.
print(pd.DataFrame({"count": label_counts, "percent": label_pct}))

#to check wether Dataset is balanced or imbalanced

# Create a figure and an axis for the bar chart.
fig, ax = plt.subplots(figsize=(6, 4))

# Plot the number of records for each class using different colors.
bars = ax.bar(["Normal (0)", "Attack (1)"], label_counts.values, color=["lightblue", "darkslateblue"])
ax.set_title("Training Set: Normal vs. Attack Traffic")
ax.set_ylabel("Number of Records")

# Display the exact record count and percentage above each bar.
for bar, pct in zip(bars, label_pct.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{int(bar.get_height()):,}\n({pct}%)",
        fontsize=9,
    )
# Adjust the y-axis to leave enough space for the labels above the bars.
ax.set_ylim(0, label_counts.max() * 1.15)

# Automatically adjust spacing to prevent chart elements from overlapping.
plt.tight_layout()

# Save the chart in the results folder at 150 DPI resolution.
plt.savefig(results_dir / "eda_target_distribution.png", dpi=150)
plt.close()


# %% Cell 8
#Attack category distribution analysis
#different types of traffic anf attacks in the dataset

# Count the number of records belonging to each attack category in the training and testing datasets.
train_cats = train_df["attack_cat"].value_counts() #select attack category form training
test_cats = test_df["attack_cat"].value_counts() #select attack category form testing

# Create a summary table comparing category counts and percentages
# between the training and testing datasets
cat_summary = pd.DataFrame({
    "train_count": train_cats,
    "train_pct": (train_cats / len(train_df) * 100).round(2),
    "test_count": test_cats,
    "test_pct": (test_cats / len(test_df) * 100).round(2),
}).fillna(0) #some attack cateogires might exist in a data set and not the other

# Display the comparison table.
print(cat_summary)



# Create a figure and axis for the grouped horizontal bar chart.
fig, ax = plt.subplots(figsize=(9, 6))

# Sort categories by training counts and align both datasets to the same category order.
categories = train_cats.sort_values().index
train_values = train_cats.reindex(categories, fill_value=0)
test_values = test_cats.reindex(categories, fill_value=0)

# Define the position of each category and the height of each bar.
y = np.arange(len(categories))
bar_height = 0.35

# Plot training and testing bars side by side.
train_bars = ax.barh(
    y - bar_height / 2,
    train_values,
    height=bar_height,
    color="#800020",
    label="Training"
)

test_bars = ax.barh(
    y + bar_height / 2,
    test_values,
    height=bar_height,
    color="#008080",
    label="Testing"
)

# Set category names on the y-axis.
ax.set_yticks(y)
ax.set_yticklabels(categories)

# Add chart title and axis label.
ax.set_title("Training vs. Testing: Attack Category Counts")
ax.set_xlabel("Number of Records")

# Add count labels next to each bar.
for bars in [train_bars, test_bars]:
    for bar in bars:
        val = bar.get_width()
        ax.text(
            val + 300,
            bar.get_y() + bar.get_height() / 2,
            f"{int(val):,}",
            va="center",
            fontsize=8
        )

# Add legend to distinguish training and testing datasets.
ax.legend()

# Leave enough space for the count labels.
ax.set_xlim(0, max(train_values.max(), test_values.max()) * 1.15)

# Adjust layout, save the chart, and display it.
plt.tight_layout()
plt.savefig(results_dir / "eda_attack_categories.png", dpi=150)
plt.close()


# --- Section (cell 9) ---
# ## Section 3: Categorical Features, Numerical Distributions, and Outliers


# %% Cell 10
# Define the categorical features to be analyzed.
cat_features = ["proto", "service", "state"]

# Compare the unique categories in training and testing datasets.

for col in cat_features: # go through each coloumn in the list
    train_vals = set(train_df[col].unique()) #extract distinct vlaues in the list convert into a set
    test_vals = set(test_df[col].unique())
    unseen = sorted(test_vals - train_vals) #identify unseen categories finds in text data not in training 
    #print the results 
    print(f"{col}: {len(train_vals)} train unique, {len(test_vals)} test unique | unseen in train: {unseen}")

# Create three subplots in one row, one for each categorical feature.

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Loop through each feature and its corresponding subplot.
for ax, col in zip(axes, cat_features):
    #count the occurences
    #keep 10 most frequent
    top_vals = train_df[col].value_counts().head(10)
    #sort and plot 
    top_vals.sort_values().plot(kind="barh", ax=ax, color="#C71585")
    ax.set_title(f"Top {col} values (Train)")
    ax.set_xlabel("Count")

# Adjust spacing to prevent overlapping elements
plt.tight_layout()

# Save the categorical feature analysis plot.
plt.savefig(results_dir / "eda_categorical_features.png", dpi=150)
plt.close()


# %% Cell 11
# Define the important numerical features to analyze.
# dur: Duration of network connection
# sbytes: Source-to-destination bytes
# dbytes: Destination-to-source bytes
# rate: Connection rate
# sttl: Source-to-destination time to live
# ct_srv_src: Number of connections to the same service and source address

key_num_cols = ["dur", "sbytes", "dbytes", "rate", "sttl", "ct_srv_src"]

# Create six subplots arranged in 2 rows and 3 columns.
fig, axes = plt.subplots(2, 3, figsize=(14, 8))

# Loop through each numerical feature and its corresponding subplot.
for ax, col in zip(axes.flat, key_num_cols):

    # Apply log1p transformation to compress large values
    # and make right-skewed distributions easier to visualize.
    sns.histplot(np.log1p(train_df[col]),bins=40,ax=ax,color="mediumvioletred")

    # Add titles and axis labels.
    ax.set_title(f"log1p({col})")
    ax.set_xlabel(f"log1p({col})")

# Adjust spacing between subplots.
plt.tight_layout()

# Save the original version with a linear Y-axis.
plt.savefig(results_dir / "eda_numerical_distributions.png", dpi=150)

# Change the Y-axis to logarithmic scale for all subplots.
for ax in axes.flat:
    ax.set_yscale("log")

# Save the second version with a logarithmic Y-axis.
plt.savefig(results_dir / "eda_numerical_distributions_logscale.png", dpi=150)

# Display the logarithmic version.
plt.close()


# %% Cell 12
# Check extreme values using IQR (1.5 * IQR rule) without removing any rows
outlier_rows = [] #empty list with outliers 
for col in key_num_cols:
    q1 = train_df[col].quantile(0.25)
    q3 = train_df[col].quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    lower = q1 - 1.5 * iqr
    count = int(((train_df[col] < lower) | (train_df[col] > upper)).sum())
    outlier_rows.append({
        "feature": col,
        "q1": round(q1, 3),
        "median": round(train_df[col].median(), 3),
        "q3": round(q3, 3),
        "iqr_outliers": count,
        "outlier_pct": round(count / len(train_df) * 100, 2), #percentage 
    })

print(pd.DataFrame(outlier_rows).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
#make siz boxplots for each feature
for ax, col in zip(axes.flat, key_num_cols):
    sns.boxplot(x=np.log1p(train_df[col]), ax=ax, color="palevioletred")
    ax.set_title(f"Boxplot of log1p({col})")

plt.tight_layout()
plt.savefig(results_dir / "eda_outliers_boxplot.png", dpi=150)
plt.close()


# --- Section (cell 13) ---
# ## Section 4: Sample Rows, Hidden Blank/Infinity Checks & Correlation Analysis


# %% Cell 14
# Preview the first 5 rows and verify there are no hidden blanks or infinities
display(train_df.head()) #return the first 5 rows of the DF

# Check for missing values in the training dataset.
print("Missing values per column:")
print(train_df.isnull().sum()[train_df.isnull().sum() > 0])

#select colomun bassed on ther data type 
#select numerical coloumns
#return column names
#exclude Id and label
#list comprehension 
num_feature_cols = [c for c in train_df.select_dtypes(include=[np.number]).columns if c not in ["id", "label"]]
#check for infinite values 
#checks everyvalue and return T if +ve or -ve infinity
inf_count = int(np.isinf(train_df[num_feature_cols]).sum().sum()) #count infinite values
print("Infinite values in numeric training features:", inf_count)

#loop through our three categorical features
#covnert value to string 
 #check if empty
 #count how many empty strings exist
 #coverts to intger
for col in ["proto", "service", "state"]:
    empty_cnt = int((train_df[col].astype(str).str.strip() == "").sum())
    #check dash holders
    dash_cnt = int((train_df[col] == "-").sum())
    print(f"{col}: empty strings = {empty_cnt}, '-' placeholder = {dash_cnt}")


# %% Cell 15
# Correlation of numeric features (excluding id) with the binary target 'label'
# Exclude the ID column because it is only a record identifier.
#select only numerical
#calculate correlations
corr_matrix = train_df.drop(columns=["id"]).select_dtypes(include=[np.number]).corr()
#select the target coloumn
#extract correlation between the label and every other numerical value 
#remove the target with itself
#sort by abs corr
target_corr = corr_matrix["label"].drop("label").sort_values(key=abs, ascending=False)

print("Top 10 numeric features most correlated with label:")
print(target_corr.head(10).round(4))

top_cols = target_corr.head(12).index.tolist() + ["label"]
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix.loc[top_cols, top_cols], annot=True, fmt=".2f", cmap="BuPu", center=0, ax=ax)
ax.set_title("Correlation Heatmap: Top 12 Numeric Features and Label (Train)")
plt.tight_layout()
plt.savefig(results_dir / "eda_correlation_heatmap.png", dpi=150)
plt.close()


# --- Section (cell 16) ---
# ### Summary of EDA Findings & Preprocessing Decisions
# 1. **Missingness & Data Hygiene:** `0` NaN values, `0` infinities, and `0` empty strings. `service` uses `'-'` as a valid placeholder category (~53.7% of training rows) and is kept as a category.
# 2. **Identifiers & Leakage:** `id` is sequential row order strongly correlated with `label` (`+0.727` train, `-0.387` test) and must be **dropped**.
# 3. **Target & Sub-categories:** Use `label` (`0`/`1`) as the binary target; keep `attack_cat` **excluded from inputs** and preserved separately for rare-attack evaluation.
# 4. **Duplicates & Outliers:** Keep repeated flow rows and extreme values—they reflect real network behaviors (e.g., scans/floods).
# 5. **Encoding & Scaling:** Fit categorical encoding (`proto`, `service`, `state`) on **training data only** with `handle_unknown="ignore"` (needed because test `state` has unseen `'ACC'` and `'CLO'`). **Do not scale** numerical features for Decision Trees.
# 6. **Validation Split:** Create a stratified validation split from the official training set only; keep the official test set untouched until final evaluation.
