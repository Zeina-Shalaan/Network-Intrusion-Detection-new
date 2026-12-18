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
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor, prepare_dataset


# Paths are built from this file's location, so the script works from any folder
PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_DIR.parent / "data" / "raw" / "UNSW_NB15_training-set.csv"
MODEL_DIR = PROJECT_DIR / "saved_model"
RESULTS_DIR = PROJECT_DIR / "results"

# Fixed seed so results are the same every run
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


# Load the data, train the final model, and save it with its settings
def main():
    # Stop early with a clear message if the dataset is missing
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}\n"
            "Check that the official CSV is inside data/raw/."
        )

    # Create the output folders if they don't exist yet
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Read the CSV and split it into features (X) and labels (y); attack categories aren't needed here
    print("Loading official training dataset...")
    train_data = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    X, y, _ = prepare_dataset(train_data)

    print(f"Training records: {len(X):,}")
    print(f"Input features: {X.shape[1]}")

    # Pipeline = preprocessing (one-hot encoding) followed by the Random Forest
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("classifier", RandomForestClassifier(**MODEL_CONFIG)),
        ]
    )

    print("\nTraining final Random Forest on the full official training set...")
    # Train on the full training set and time it
    start_time = time.time()
    pipeline.fit(X, y)
    training_time = time.time() - start_time

    # Save the whole trained pipeline so evaluate.py can load it
    model_path = MODEL_DIR / "random_forest_final.joblib"
    joblib.dump(pipeline, model_path)

    # Save the model settings to a JSON file (same keys as the notebook writes)
    config = {
        "model": "Random Forest",
        **MODEL_CONFIG,
        "target": "label",
        "positive_class": "Attack (1)",
        "excluded_features": ["id", "attack_cat"],
        "categorical_features": ["proto", "service", "state"],
        "validation_split": 0.2,
        "validation_random_state": RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,
    }

    config_path = RESULTS_DIR / "final_model_configuration.json"
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    # Save the training time separately so evaluate.py can add it to the metrics table
    training_time_path = RESULTS_DIR / "final_training_time.json"
    with open(training_time_path, "w", encoding="utf-8") as file:
        json.dump({"Training_Time": training_time}, file, indent=4)

    # Print a short summary
    print("\nTraining complete.")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Saved model: {model_path}")
    print(f"Saved configuration: {config_path}")


# Only run main() when this file is run directly, not when it's imported
if __name__ == "__main__":
    main()
