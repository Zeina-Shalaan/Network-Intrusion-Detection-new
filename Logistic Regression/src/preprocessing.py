"""
preprocessing.py — Person 1 (Logistic Regression workstream)
UNSW-NB15 binary classification.

Contract (Section 4 / 4.1):
  - Encoders and scalers are FIT ON TRAINING DATA ONLY.
  - Validation and test are TRANSFORMED, never fit.
  - The fitted ColumnTransformer is persisted alongside the model.
  - Feature names are recoverable for RQ2 (coefficient / permutation importance).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED: int = 42

NUMERIC_FEATURES: list[str] = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports",
]
CATEGORICAL_FEATURES: list[str] = ["proto", "service", "state"]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXCLUDED_COLUMNS: list[str] = ["id", "label", "attack_cat"]

TARGET_COLUMN: str = "label"
POSITIVE_CLASS: int = 1


def build_preprocessor() -> ColumnTransformer:
    """
    LR input representation per Section 4.1: encoded AND scaled features.
    - numeric: StandardScaler
    - categorical: OneHotEncoder(handle_unknown='ignore') so unseen test
      categories produce all-zero rows rather than raising.
    """
    numeric_pipe = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_pipe = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_transform_train(preprocessor: ColumnTransformer,
                        X_tr: pd.DataFrame):
    """FIT + TRANSFORM on training only. Never call this on val/test."""
    Xt = preprocessor.fit_transform(X_tr)
    return np.asarray(Xt)


def transform(preprocessor: ColumnTransformer, X: pd.DataFrame):
    """TRANSFORM ONLY. Used for validation, test, and any inference."""
    Xt = preprocessor.transform(X)
    return np.asarray(Xt)


def get_feature_names_out(preprocessor: ColumnTransformer) -> list[str]:
    """Post-encoding column names — required for LR coefficient analysis (RQ2)."""
    return list(preprocessor.get_feature_names_out())


def save_preprocessor(preprocessor: ColumnTransformer, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str | Path) -> ColumnTransformer:
    return joblib.load(path)


def save_feature_metadata(preprocessor: ColumnTransformer,
                          path: str | Path) -> None:
    """Freeze the exact post-encoding feature list for reproducibility."""
    feature_names = get_feature_names_out(preprocessor)

    meta = {
        "seed": SEED,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_columns": EXCLUDED_COLUMNS,
        "post_encoding_features": get_feature_names_out(preprocessor),
        "n_post_encoding_features": len(feature_names),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
    json.dumps(meta, indent=2),
    encoding="utf-8"
)