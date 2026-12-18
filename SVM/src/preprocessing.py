"""Load supplied UNSW-NB15 data and create a leakage-safe train/validation split."""
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parent / "data" / "raw"
RESULTS_DIR = ROOT / "results"
TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"
FEATURE_FILE = DATA_DIR / "NUSW-NB15_features.csv"
TARGET = "label"
CATEGORY = "attack_cat"
DROP_FROM_FEATURES = ["id", CATEGORY, TARGET]
RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

def load_training_data():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_FILE}")
    df = pd.read_csv(TRAIN_FILE, low_memory=False)
    validate_dataset(df, "training")
    return df

def validate_dataset(df, name):
    required = {TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} CSV is missing required columns: {sorted(missing)}")
    labels = set(pd.to_numeric(df[TARGET], errors="raise").dropna().unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{name} label must contain only 0 and 1; found {labels}")
    if df[TARGET].isna().any():
        raise ValueError(f"{name} label contains missing values.")

def make_preprocessor(X: pd.DataFrame):
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [c for c in X.columns if c not in numeric_columns]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], remainder="drop")

def prepare_split():
    df = load_training_data()
    y = df[TARGET].astype(int)
    categories = (df[CATEGORY].fillna("Unknown").astype(str).str.strip()
                  if CATEGORY in df.columns else pd.Series("Unknown", index=df.index))
    X = df.drop(columns=[c for c in DROP_FROM_FEATURES if c in df.columns])
    X_train, X_val, y_train, y_val, cat_train, cat_val = train_test_split(
        X, y, categories, test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE, stratify=y
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "UNSW-NB15 supplied training CSV",
        "random_state": RANDOM_STATE,
        "validation_fraction": VALIDATION_SIZE,
        "full_training_rows": int(len(df)),
        "train_split_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "feature_count_before_encoding": int(X.shape[1]),
        "feature_columns": X.columns.tolist(),
        "numeric_columns": X.select_dtypes(include=["number", "bool"]).columns.tolist(),
        "categorical_columns": [c for c in X.columns if c not in X.select_dtypes(include=["number", "bool"]).columns]
    }
    (RESULTS_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    return X_train, X_val, y_train, y_val, cat_train, cat_val

if __name__ == "__main__":
    X_train, X_val, y_train, y_val, _, _ = prepare_split()
    print(f"Training split: {X_train.shape}")
    print(f"Validation split: {X_val.shape}")
    print("Training labels:\n", y_train.value_counts().sort_index().to_string())
    print("Validation labels:\n", y_val.value_counts().sort_index().to_string())
