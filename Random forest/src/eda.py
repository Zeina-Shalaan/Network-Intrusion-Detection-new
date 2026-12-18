

import matplotlib
matplotlib.use("Agg")


# --- Section (cell 0) ---
# # Exploratory Data Analysis (EDA)


# %% Cell 1
from pathlib import Path  # pathlib is a Python library for working with file and folder paths.
import pandas as pd  #lib working with structured data 
import matplotlib.pyplot as plt # visualization library
import seaborn as sns  # statistical data visualization library


# %% Cell 2

# Dataset paths
MODEL_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = MODEL_ROOT.parent / "data" / "raw"  # central UNSW-NB15 raw files

#combine paths using / overloading operator to create full paths to the training and testing datasets
train_path = DATA_DIR / "UNSW_NB15_training-set.csv"
test_path = DATA_DIR / "UNSW_NB15_testing-set.csv"

# Load datasets
train = pd.read_csv(train_path, encoding="utf-8-sig")
test = pd.read_csv(test_path, encoding="utf-8-sig")

# 1. Dataset dimensions
print("\n========== DATASET SHAPES ==========")
print("Training:", train.shape) #returns a tuple representing the num of rows and num of columns in the dataset
print("Testing:", test.shape)

# 2. Column names
print("\n========== COLUMN NAMES ==========")
print(train.columns.tolist()) #retrieves col names as a list

# 3. Data types
print("\n========== DATA TYPES ==========")
print(train.dtypes) 

# 4. Missing values
print("\n========== MISSING VALUES ==========")
print("Training:")
print(train.isnull().sum()[train.isnull().sum() > 0])

print("\nTesting:")
print(test.isnull().sum()[test.isnull().sum() > 0])

# 5. Duplicate records
print("\n========== DUPLICATES ==========")
print("Training duplicates:", train.duplicated().sum())
print("Testing duplicates:", test.duplicated().sum())

# 6. Binary target distribution
print("\n========== BINARY LABEL DISTRIBUTION ==========")

for name, df in [("Training", train), ("Testing", test)]:
    print(f"\n{name}:")
    print(df["label"].value_counts())
    print(df["label"].value_counts(normalize=True) * 100)

# 7. Attack category distribution
print("\n========== ATTACK CATEGORY DISTRIBUTION ==========")

for name, df in [("Training", train), ("Testing", test)]:
    print(f"\n{name}:")
    print(df["attack_cat"].value_counts(dropna=False))


# %% Cell 3

# Detailed dataset inspection
#iterate through both datasets 
for name, df in [("TRAINING", train), ("TESTING", test)]:

    print(f"\n{'='*50}")
    print(f"{name} DATASET")
    print(f"{'='*50}")

    # Missing values
    print("\n1. Missing values:")
    missing = df.isnull().sum() #check if any value is null and return the sum of null values for each column
    #shows only the columns with missing values if any
    print(missing[missing > 0] if missing.sum() > 0 else "No missing values")

    # Duplicates
    print("\n2. Duplicate records:")
    print(df.duplicated().sum())

    # Binary target distribution
    print("\n3. Binary label distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nBinary label percentages:")
    print((df["label"].value_counts(normalize=True).sort_index() * 100).round(2))

    # Attack category distribution
    print("\n4. Attack category distribution:")
    print(df["attack_cat"].value_counts(dropna=False))


# %% Cell 4
# Display complete attack category distribution

for name, df in [("TRAINING", train), ("TESTING", test)]:

    print(f"\n===== {name} ATTACK CATEGORIES =====")

    print(
        df["attack_cat"]
        .value_counts(dropna=False)
        .to_string()
    )


# --- Section (cell 5) ---
# ## 1. Class Distribution
# Visualize the distribution of Normal and Attack records.
#
# ## 2. Attack Category Distribution
# Compare the frequency of individual attack categories
# in the training and testing datasets.


# %% Cell 6
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 2, figsize=(12, 5)) #creating the charts 
#zip combines the axes and the dataset names into pairs for iteration 
for ax, (name, df) in zip(
    axes,
    [("Training Dataset", train), ("Testing Dataset", test)]
):
    counts = df["label"].value_counts().sort_index()

    ax.bar(
        ["Normal (0)", "Attack (1)"],
        counts.values
    )

    ax.set_title(name)
    ax.set_xlabel("Traffic Class")
    ax.set_ylabel("Number of Records")

    for i, value in enumerate(counts.values):
        ax.text(i, value + 1000, f"{value:,}", ha="center")

fig.subplots_adjust(wspace=0.3, bottom=0.15)
plt.close()


# %% Cell 7

# Attack category distribution
#comparing the frequency of each attack category between the training and testing datasets 

train_categories = train["attack_cat"].astype(str).str.strip()
test_categories = test["attack_cat"].astype(str).str.strip()

category_data = pd.concat([
    pd.DataFrame({
        "Attack Category": train_categories,
        "Dataset": "Training"
    }),
    pd.DataFrame({
        "Attack Category": test_categories,
        "Dataset": "Testing"
    })
])

plt.figure(figsize=(13, 6))

sns.countplot(
    data=category_data,
    x="Attack Category",
    hue="Dataset",
    order=train_categories.value_counts().index
)

plt.title("Attack Category Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Records")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.close()


# --- Section (cell 8) ---
# ## Feature Type Analysis


# %% Cell 9
# Separate categorical and numerical columns

categorical_columns = train.select_dtypes( include =["object"]).columns.tolist() #select col basedon their data types

numerical_columns = train.select_dtypes( exclude =["object"]).columns.tolist()

print("Categorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)

print("\nNumber of categorical columns:", len(categorical_columns))
print("Number of numerical columns:", len(numerical_columns))


# %% Cell 10
# Inspect the ID column
print("ID information:")
print("Unique IDs:", train["id"].nunique()) #distinct values 
print("Total rows:", len(train))
print("First 10 IDs:", train["id"].head(10).tolist())
print("Last 10 IDs:", train["id"].tail(10).tolist())

# Inspect categorical feature values
for column in ["proto", "service", "state"]:
    print(f"\n{column.upper()}")
    print("Unique values:", train[column].nunique())
    print(train[column].value_counts().head(15))


# %% Cell 11
for column in ["proto", "service", "state"]:
    print(f"\n{'=' * 40}")
    print(f"{column.upper()} — TRAINING")
    print(train[column].value_counts().to_string())

    print(f"\n{column.upper()} — TESTING")
    print(test[column].value_counts().to_string())


# %% Cell 12
# Compare unique categorical values between training and testing

for column in ["proto", "service", "state"]:
    train_values = set(train[column].dropna().unique()) # unique , remove missing vals 
    test_values = set(test[column].dropna().unique())

    unseen_values = test_values - train_values #returns the elements that are in the first set but not the second one 

    print(f"\n{column.upper()}")
    print("Unique values in training:", len(train_values))
    print("Unique values in testing:", len(test_values))
    print("Values in testing but not training:", unseen_values)


# --- Section (cell 13) ---
# ## Numerical Feature Analysis


# %% Cell 14
# Summary statistics for numerical features , overview 

numerical_features = train.select_dtypes(
    include=["int64", "float64"]
).columns.drop(["id", "label"])

train[numerical_features].describe().T


# %% Cell 15
import numpy as np #numerical lib 

# Check numerical features in both datasets

for name, df in [("TRAINING", train), ("TESTING", test)]:
    numeric_data = df[numerical_features] #selects numerical we identified earlier 

    print(f"\n{name}")
    print("Missing values:", numeric_data.isna().sum().sum())
    print("Infinite values:", np.isinf(numeric_data).sum().sum())


# --- Section (cell 16) ---
# preparing the data for the random forest


# %% Cell 17
# Preserve attack categories separately for later analysis

train_attack_cat = train["attack_cat"].astype(str).str.strip().copy() #retrive attack cat and work on a copy not on the orignial dataframe
test_attack_cat = test["attack_cat"].astype(str).str.strip().copy()

# Separate binary target labels
y = train["label"].copy() # y is the training labels 
y_test = test["label"].copy() # contains offical testing labels 

print("Training attack categories:", len(train_attack_cat))
print("Testing attack categories:", len(test_attack_cat))

print("\nTraining target shape:", y.shape)
print("Testing target shape:", y_test.shape)


# --- Section (cell 18) ---
# creates actual input datasets used by our model


# %% Cell 19
# Separate input features from target and analysis labels

#remove those columns
X = train.drop(columns=["id", "attack_cat", "label"])


X_test = test.drop(columns=["id", "attack_cat", "label"])

print("Training features:", X.shape)
print("Testing features:", X_test.shape)

print("\nFeatures used by Random Forest:")
print(X.columns.tolist())


# --- Section (cell 20) ---
# spliting the data into training and validation sets


# --- Section (cell 21) ---
# training subset -> offical training data 80% 
# validation subset -> 20% of offical training data 
# offical testing dataset the big original one


# %% Cell 22
from sklearn.model_selection import train_test_split
#to split intoa smaller training subset and a validaton subset 

X_train, X_val, y_train, y_val, attack_cat_train, attack_cat_val = train_test_split(
    X, #input features
    y, # binary target label 
    train_attack_cat, #correspondinf attack categories 
    test_size=0.2,
    random_state=42,
    stratify=y
)
# 20 % of data is for validation , 80% allocated to training 
print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)

print("\nTraining labels:")
print(y_train.value_counts())

print("\nValidation labels:")
print(y_val.value_counts())

print("\nValidation attack categories:", len(attack_cat_val))


# --- Section (cell 23) ---
# ## Data Preprocessing


# %% Cell 24
from sklearn.compose import ColumnTransformer #applies different preprocessing operations to different columns
from sklearn.preprocessing import OneHotEncoder #converts categorical values into numerical binary columns, because the forest operates on numerical input features 

# Identify categorical and numerical input features
categorical_features = ["proto", "service", "state"] #model input , 3 categorical features 

#from the x_train(only input feaures that the model will actually receive) , not the og database 
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numerical", "passthrough", numerical_features) #passthrough , means leave selected columns unchanged 
    ]
)

print("Categorical features:", categorical_features)
print("Number of numerical features:", len(numerical_features))


# %% Cell 25
# Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train) #learn necessary infor from the data 

# Apply the same fitted preprocessing to validation and testing
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("Processed training shape:", X_train_processed.shape)
print("Processed validation shape:", X_val_processed.shape)
print("Processed testing shape:", X_test_processed.shape)


# --- Section (cell 26) ---
# checking processed data for invalid values


# %% Cell 27
import numpy as np
#after processing the data, need to check there are not invalid numerical values 

print("Training contains NaN:", np.isnan(X_train_processed.data).any()) #not a number 
print("Validation contains NaN:", np.isnan(X_val_processed.data).any()) 

print("Training contains infinity:", np.isinf(X_train_processed.data).any())#whether elements are infinite 
print("Validation contains infinity:", np.isinf(X_val_processed.data).any())


# %% Cell 28
#retrieves the names of the columns generated by the fitted preprocessor
feature_names = preprocessor.get_feature_names_out()

print("Total processed features:", len(feature_names))
print("\nFirst 20 features:")
print(feature_names[:20])


# %% Cell 29
import pandas as pd

#save feature names to a CSV file 
feature_names_df = pd.DataFrame({
    "feature_name": feature_names
})

feature_names_df.to_csv(
    MODEL_ROOT / "results" / "processed_feature_names.csv",
    index=False
)

print("Feature names saved successfully!")


# --- Section (cell 30) ---
# Note: label is what the classifier predicts. attack_cat is preserved separately to analyze which attack types the classifier detects.
