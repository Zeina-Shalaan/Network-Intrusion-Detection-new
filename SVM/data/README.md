# Dataset

The three files in this directory were supplied by the project user:
- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`
- `NUSW-NB15_features.csv`

Training file: 175,341 rows × 45 columns.
Official testing file: 82,332 rows × 45 columns.

The two CSVs have matching columns. The binary target is `label` (0 = Normal, 1 = Attack). `attack_cat` is excluded from model features and used only for post-prediction attack-category analysis.

Do not use the official testing CSV for model development or tuning.
