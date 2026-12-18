"""Exploratory Data Analysis — Person 1 (Logistic Regression, Mira Micheal).

Converted from notebooks/eda.ipynb. Reads raw CSVs from the central data/raw/ folder.
"""


# %% Cell 0
# notebooks/eda.ipynb  — Cell 1
from pathlib import Path
import pandas as pd

# Adjust these two paths to wherever your installed data actually lives.
MODEL_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = MODEL_ROOT.parent / "data" / "raw"   # central UNSW-NB15 raw files

TRAIN_PATH = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_PATH  = DATA_DIR / "UNSW_NB15_testing-set.csv"

# Load separately. Do NOT concatenate.
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

print("Train file:", TRAIN_PATH.name, "| shape:", train_df.shape)
print("Test  file:", TEST_PATH.name,  "| shape:", test_df.shape)


# %% Cell 1
print("TRAIN shape:", train_df.shape)
print("TEST  shape:", test_df.shape)
print("Train columns:", train_df.shape[1], "| Test columns:", test_df.shape[1])
print("Same column order:", list(train_df.columns) == list(test_df.columns))
print("\nDtypes:")
print(train_df.dtypes.value_counts())
print("\nTarget column present:", "label" in train_df.columns)
print("label values (train):", sorted(train_df["label"].unique()))
print("label values (test) :", sorted(test_df["label"].unique()))


# %% Cell 2
# notebooks/eda.ipynb  — Cell 3
print("=== label counts (train) ===")
print(train_df["label"].value_counts(dropna=False).sort_index())
print("\n=== label counts (test) ===")
print(test_df["label"].value_counts(dropna=False).sort_index())

print("\n=== attack_cat counts (train, raw) ===")
print(train_df["attack_cat"].value_counts(dropna=False))

print("\n=== attack_cat counts (test, raw) ===")
print(test_df["attack_cat"].value_counts(dropna=False))


# %% Cell 3
for name, df in [("TRAIN", train_df), ("TEST", test_df)]:
    s = df["attack_cat"]
    print(f"=== {name} : attack_cat raw diagnosis ===")
    print("dtype:", s.dtype)
    print("nulls:", s.isna().sum())
    print("empty/whitespace-only strings:",
          ((s.astype(str).str.strip() == "") & s.notna()).sum())
    print("values with leading/trailing whitespace:",
          (s.astype(str) != s.astype(str).str.strip()).sum())
    print("unique raw values:", s.nunique(dropna=False))
    print("raw repr of uniques:")
    print(sorted(s.dropna().astype(str).unique()))
    print()


# %% Cell 4
import numpy as np

def clean_attack_cat(df):
    out = df.copy()
    s = out["attack_cat"].astype("string").str.strip()
    s = s.replace({"": pd.NA})
    out["attack_cat_clean"] = s
    return out

train_an = clean_attack_cat(train_df)
test_an  = clean_attack_cat(test_df)

train_cats = set(train_an["attack_cat_clean"].dropna().unique())
test_cats  = set(test_an["attack_cat_clean"].dropna().unique())

print("TRAIN categories (clean):", sorted(train_cats))
print("TEST  categories (clean):", sorted(test_cats))

print("\nOnly in TRAIN:", sorted(train_cats - test_cats))
print("Only in TEST :", sorted(test_cats - train_cats))
print("Shared       :", sorted(train_cats & test_cats))

# Lowercase-normalized check (to catch 'Dos' vs 'DoS', 'backdoor' vs 'Backdoor')
low_train = {c.lower() for c in train_cats}
low_test  = {c.lower() for c in test_cats}
print("\nCase-insensitive only-in-TRAIN:", sorted(low_train - low_test))
print("Case-insensitive only-in-TEST :", sorted(low_test - low_train))


# %% Cell 5
print("=== TRAIN attack_cat_clean counts ===")
print(train_an["attack_cat_clean"].value_counts(dropna=False))
print("\n=== TEST attack_cat_clean counts ===")
print(test_an["attack_cat_clean"].value_counts(dropna=False))

# Sanity: every row with label==1 should have a non-null attack_cat,
# and every row with label==0 should be 'Normal' (or null, depending on distribution).
print("\nTRAIN label x attack_cat_clean (top):")
print(pd.crosstab(train_an["label"], train_an["attack_cat_clean"].fillna("<NA>")).iloc[:5])
print("\nRows label==1 but attack_cat_clean null (train):",
      ((train_an["label"] == 1) & train_an["attack_cat_clean"].isna()).sum())
print("Rows label==0 but attack_cat_clean null (train):",
      ((train_an["label"] == 0) & train_an["attack_cat_clean"].isna()).sum())


# %% Cell 6
import os
ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "data" / "analysis"
os.makedirs(ANALYSIS_DIR, exist_ok=True)

train_an[["label", "attack_cat_clean"]].to_csv(
    ANALYSIS_DIR / "train_attackcat_aligned.csv", index=True)
test_an[["label", "attack_cat_clean"]].to_csv(
    ANALYSIS_DIR / "test_attackcat_aligned.csv", index=True)

print("Saved aligned analysis files.")
print("Train aligned shape:", train_an[["label","attack_cat_clean"]].shape)
print("Test  aligned shape:", test_an[["label","attack_cat_clean"]].shape)


# %% Cell 7
missing = train_df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("Columns with missing values (TRAIN):")
print(missing if len(missing) else "  (none)")

missing_test = test_df.isna().sum()
missing_test = missing_test[missing_test > 0].sort_values(ascending=False)
print("\nColumns with missing values (TEST):")
print(missing_test if len(missing_test) else "  (none)")

# Also check infinities in numeric columns — UNSW-NB15 has a few (e.g. rate features)
import numpy as np
num_cols = train_df.select_dtypes(include=[np.number]).columns
inf_counts = np.isinf(train_df[num_cols]).sum()
inf_counts = inf_counts[inf_counts > 0]
print("\nNumeric columns with ±inf (TRAIN):")
print(inf_counts if len(inf_counts) else "  (none)")


# %% Cell 8
# notebooks/eda.ipynb — Cell 9
cat_cols = train_df.select_dtypes(include=["object"]).columns.tolist()
num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

print("Categorical (object) columns:", cat_cols)
print("Numeric columns count:", len(num_cols))

# The usual UNSW-NB15 categorical trio: proto, service, state
# plus label and attack_cat (target / analysis-only, not features)
print("\nIdentifier-like / non-predictive candidates:")
for c in ["id", "label", "attack_cat"]:
    if c in train_df.columns:
        print(f"  {c}: dtype={train_df[c].dtype}, "
              f"nunique={train_df[c].nunique()}, "
              f"sample={train_df[c].head(3).tolist()}")


# %% Cell 9
# notebooks/eda.ipynb — Cell 10
# Check: is 'id' sequential? Does it correlate with label (leakage)?
if "id" in train_df.columns:
    print("Train id range:", train_df["id"].min(), "->", train_df["id"].max())
    print("Train id monotonic:", train_df["id"].is_monotonic_increasing)
    print("Test  id range:", test_df["id"].min(), "->", test_df["id"].max())

    # Leakage probe: mean label by id-decile
    train_df["_id_decile"] = pd.qcut(train_df["id"], 10, labels=False, duplicates="drop")
    print("\nMean label by id decile (leakage probe):")
    print(train_df.groupby("_id_decile")["label"].mean().round(3))
    train_df.drop(columns="_id_decile", inplace=True)


# %% Cell 10
# notebooks/eda.ipynb — Cell 11
feat_cols_for_dup = [c for c in train_df.columns if c not in ("id", "label", "attack_cat")]
dup_train = train_df.duplicated(subset=feat_cols_for_dup).sum()
print("Duplicate feature rows in TRAIN (excluding id/label/attack_cat):", dup_train)
print("As % of train:", round(100 * dup_train / len(train_df), 2), "%")


# %% Cell 11
# notebooks/eda.ipynb — Cell 12
EXCLUDE = {"id", "label", "attack_cat"}
feature_cols = [c for c in train_df.columns if c not in EXCLUDE]

num_features = [c for c in feature_cols if train_df[c].dtype != "object"]
cat_features = [c for c in feature_cols if train_df[c].dtype == "object"]

print("Numeric features (", len(num_features), "):")
print(num_features)
print("\nCategorical features (", len(cat_features), "):")
print(cat_features)
print("\nTotal raw features:", len(feature_cols))


# %% Cell 12
# notebooks/eda.ipynb — Cell 13
from sklearn.model_selection import train_test_split

SEED = 42

X_train_full = train_df[feature_cols].copy()
y_train_full = train_df["label"].copy()

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.20, stratify=y_train_full, random_state=SEED
)

print("Train split:", X_tr.shape, "| label balance:", y_tr.mean().round(3))
print("Val   split:", X_val.shape, "| label balance:", y_val.mean().round(3))

# Per-category counts in the validation split — critical for Worms
val_an = train_an.loc[X_val.index, "attack_cat_clean"]
print("\nValidation per-category counts:")
print(val_an.value_counts())


# %% Cell 13
# notebooks/eda.ipynb — Cell 14
from pathlib import Path
import sys

# Resolve src whether the kernel starts in the project or notebooks directory.
src_candidates = [Path(__file__).resolve().parent, Path.cwd() / "src", Path.cwd().parent / "src"]
src_dir = next((path for path in src_candidates if path.is_dir()), None)
if src_dir is None:
    raise ModuleNotFoundError("Could not locate the src directory for preprocessing.py")
sys.path.insert(0, str(src_dir.resolve()))

import numpy as np
import preprocessing as pp

# 1. Fit ONLY on the training split (X_tr), transform val / test
pre = pp.build_preprocessor()
Xt_tr  = pp.fit_transform_train(pre, X_tr)
Xt_val = pp.transform(pre, X_val)
Xt_te  = pp.transform(pre, test_df)   # test_df is the official test frame loaded in Cell 1

print("Post-encoding feature count:", len(pp.get_feature_names_out(pre)))
print("X_tr  ->", Xt_tr.shape)
print("X_val ->", Xt_val.shape)
print("X_te  ->", Xt_te.shape)
print("No NaN in val :", not np.isnan(Xt_val).any())
print("No NaN in test:", not np.isnan(Xt_te).any())

# 2. Leakage self-test: refit a second preprocessor with val APPENDED to train.
#    If val had been used in fitting, the mean/std would shift. It must NOT.
pre_leak = pp.build_preprocessor()
import pandas as pd
_ = pp.fit_transform_train(pre_leak, pd.concat([X_tr, X_val], ignore_index=True))

# Compare the scaler mean learned from X_tr alone vs X_tr+X_val.
# If the pipeline correctly fits on X_tr only, these differ; if the pipeline
# were "peeking", they'd be identical and there'd be a leak.
scaler_only_tr   = pre.named_transformers_["num"].mean_
scaler_with_val  = pre_leak.named_transformers_["num"].mean_
delta = float(np.max(np.abs(scaler_only_tr - scaler_with_val)))
print("\nLeakage self-test — max |Δscaler.mean| (train-only vs train+val):",
      round(delta, 6))
print("PASS (non-zero delta ⇒ val NOT used in fitting):", delta > 1e-6)

# 3. Save fitted artefacts next to the eventual model
pp.save_preprocessor(pre, Path(__file__).resolve().parents[1] / "saved_model" / "preprocessor.joblib")
print("\nSaved preprocessor.")
