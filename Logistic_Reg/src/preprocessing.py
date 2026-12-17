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

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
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
#id ->not useful for LR, attack_cat -> for multi-class classification, label -> target
EXCLUDED_COLUMNS: list[str] = ["id", "label", "attack_cat"]

TARGET_COLUMN: str = "label"
#Positive = Attack, Negative = Normal
POSITIVE_CLASS: int = 1


#Build a preprocessor for the logistic regression model.
#numeric: StandardScaler (standardizes features :mean =0 ,std=1).
# categorical: OneHotEncoder(handle_unknown='ignore') so unseen test
    # categories produce all-zero rows rather than raising.
def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False, #name columns simple names after transformation 
    )
# FIT + TRANSFORM on training only. Never call this on validation/test.

def fit_transform_train(preprocessor: ColumnTransformer,
                        X_tr: pd.DataFrame):
    Xt = preprocessor.fit_transform(X_tr)
    return np.asarray(Xt)

# TRANSFORM ONLY. Used for validation, test, and any inference.
def transform(preprocessor: ColumnTransformer, X: pd.DataFrame):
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
