"""
Train the final Random Forest pipeline on the full official UNSW-NB15
training set and save the fitted preprocessing + classifier pipeline.

Run from any working directory:
    python src/train.py
"""

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor, prepare_dataset


PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_DIR / "data" / "raw" / "UNSW_NB15_training-set.csv"
MODEL_DIR = PROJECT_DIR / "saved_model"
RESULTS_DIR = PROJECT_DIR / "results"

RANDOM_STATE = 42

# Selected configuration from validation experiments.
MODEL_CONFIG = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "class_weight": None,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}\n"
            "Check that the official CSV is inside data/raw/."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading official training dataset...")
    train_data = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    X, y, _ = prepare_dataset(train_data)

    print(f"Training records: {len(X):,}")
    print(f"Input features: {X.shape[1]}")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("classifier", RandomForestClassifier(**MODEL_CONFIG)),
        ]
    )

    print("\nTraining final Random Forest on the full official training set...")
    start_time = time.time()
    pipeline.fit(X, y)
    training_time = time.time() - start_time

    model_path = MODEL_DIR / "random_forest_final.joblib"
    joblib.dump(pipeline, model_path)

    config = dict(MODEL_CONFIG)
    config["training_time_seconds"] = training_time
    config["training_records"] = len(X)
    config["input_feature_count"] = X.shape[1]

    config_path = RESULTS_DIR / "final_model_configuration.json"
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print("\nTraining complete.")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Saved model: {model_path}")
    print(f"Saved configuration: {config_path}")


if __name__ == "__main__":
    main()
