
## Contents

data/
├── raw/
│   ├── UNSW_NB15_training-set.csv  # Official training set 
│   └── UNSW_NB15_testing-set.csv   # Official testing set 
└── README.md 

## Dataset Summary

1-Dataset: UNSW-NB15 (official pre-split training and testing CSVs)
2-Target column: label (`0` = Normal, `1` = Attack)
  - Training set: `56,000` Normal (`31.94%`), `119,341` Attack (`68.06%`)
  - Official test set: `37,000` Normal (`44.94%`), `45,332` Attack (`55.06%`)
3- **Excluded from model inputs:**
  - `id` (sequential row identifier)
  - `attack_cat` (9 attack sub-categories + `Normal`, kept strictly separate for post-prediction RQ3 rare-attack analysis)
4- **Predictive input features:** 42 features (39 numerical flow/timing/count features + 3 categorical features: `proto`, `service`, `state`).

## Obtaining the Raw Files

The raw CSV files (~45.5 MB combined) are listed in `.gitignore` so large datasets are not uploaded to GitHub or oversized submission archives. To reproduce runs locally, download the official pre-split UNSW-NB15 training and testing CSV files from the UNSW Canberra Cyber dataset portal (or the official Kaggle mirror of `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`) and place both files in `data/raw/`.

## Why Model-Specific Processed Data Stays Separate

Each team member designed and ran their own independent preprocessing pipeline (scaled inputs for Logistic Regression and SVM; unscaled inputs for Decision Tree and Random Forest). To preserve each workstream's independence and avoid a shared preprocessing pipeline, model-specific processed outputs remain inside their respective folders:

- `decision Tree/data/processed/` — Decision Tree encoded splits, test bundle, and feature-name lists
- `Logistic_Reg/data/analysis/` — Row-aligned cleaned `attack_cat` files used by `Logistic_Reg/src/evaluate.py`
