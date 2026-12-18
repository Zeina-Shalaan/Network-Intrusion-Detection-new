"""
Reusable preprocessing utilities for the UNSW-NB15 Random Forest workstream.

Expected input columns:
- Target: label (0 = Normal, 1 = Attack)
- Attack category: attack_cat (kept separately for post-hoc analysis)
- Identifier: id (excluded from model inputs)
- Categorical features: proto, service, state
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


TARGET_COLUMN = "label"
CATEGORY_COLUMN = "attack_cat"
IDENTIFIER_COLUMN = "id"
CATEGORICAL_FEATURES = ["proto", "service", "state"] 
#when you add * before the var name , it unpacks the list into individual elements 


def prepare_dataset(dataframe):
    """
    Separate model inputs, binary target, and attack categories.

    Returns:
        X: model input features (id, attack_cat, and label excluded)
        y: binary target
        attack_categories: original attack_cat labels for post-hoc analysis
    """
    required_columns = {
        TARGET_COLUMN,
        CATEGORY_COLUMN,
        IDENTIFIER_COLUMN,
        *CATEGORICAL_FEATURES,
    }
    missing = required_columns.difference(dataframe.columns)  #returns the elements from the first set that are notin 2nd set
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    y = dataframe[TARGET_COLUMN].copy() #retreive the column with name label , then copy 
    attack_categories = dataframe[CATEGORY_COLUMN].astype(str).str.strip()

    X = dataframe.drop(
        columns=[IDENTIFIER_COLUMN, CATEGORY_COLUMN, TARGET_COLUMN]
    ).copy()

    return X, y, attack_categories


def build_preprocessor(X):
    """
    Build a ColumnTransformer.

    One-hot encoding is fitted later inside the model Pipeline, using only
    the training data to be based on actual model input features. Unknown categories are ignored at transform time.
    Numerical features are passed through without scaling (not required
    for Random Forest).
    """
    categorical_features = [
        #loop through the list of categorical features , check whether that column exists in the input dataframe
        column for column in CATEGORICAL_FEATURES if column in X.columns
    ]
    """
    categorical_features = []

for column in CATEGORICAL_FEATURES:
    if column in X.columns:
        categorical_features.append(column)"""

    #Go through every column in X and include it if it isn't in the categorical feature list
    numerical_features = [
        column
        for column in X.columns
        if column not in categorical_features
    ]

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            ("numerical", "passthrough", numerical_features),
        ]
    )
