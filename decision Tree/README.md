# Network Intrusion Detection — Decision Tree Classifier (UNSW-NB15)

**Author:** Maya Shalash (Person 2 — Decision Tree Workstream)  
**Task:** Supervised Binary Classification (`0` = Normal, `1` = Attack)  
**Dataset:** Official UNSW-NB15 (`175,341` training / `82,332` testing records)

---

## Project Structure

```text
decision Tree/
├── data/
│   ├── raw/                  # Untouched official UNSW-NB15 CSV files
│   └── processed/            # Encoded train/val/test bundles & feature lists
├── experiments/
│   ├── experiment_log.csv            # All 29 logged runs (Baseline + Exp 1-5)
│   └── hyperparameter_comparison.csv # Ranked unique configurations (selected_final=True)
├── notebooks/
│   └── eda.ipynb             # Executed Exploratory Data Analysis (Sections 1-4)
├── research/
│   └── algorithm_research.md # Decision Tree theory & scikit-learn parameter notes
├── results/                  # Plots, official test predictions, RQ1/RQ2/RQ3 tables & rules
├── saved_model/              # Saved baseline/final Decision Trees & fitted preprocessors
├── src/
│   ├── preprocessing.py      # Stratified 80/20 split & zero-leakage OneHotEncoder pipeline
│   ├── train.py              # Baseline, 5 complexity/weighting experiments, full-train refit
│   └── evaluate.py           # Metrics, official test evaluation, RQ2, RQ3, interpretability
├── requirements.txt
├── report.md                 # Complete 18-section individual report
└── README.md
```

---

## Environment Setup

Built with **Python 3.11.9** inside an isolated `.venv` (`RANDOM_STATE = 42` throughout):

```powershell
# Activate virtual environment (PowerShell)
.\.venv\Scripts\Activate.ps1

# Or install dependencies directly with the venv Python
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verified library versions: `pandas 3.1.2`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `joblib 1.6.0`, `notebook 7.6.6`.

---

## How to Run the Pipeline

```powershell
# 1. Run preprocessing (stratified 80/20 split + unscaled numericals + OneHotEncoder on train only)
.\.venv\Scripts\python.exe src\preprocessing.py

# 2. Train final selected model on 100% of official training data (175,341 rows)
.\.venv\Scripts\python.exe src\train.py

# 3. Run interpretability visualization & decision-path examples (or call evaluate_final_test / RQ2 / RQ3)
.\.venv\Scripts\python.exe src\evaluate.py
```

---

## Final Model & Official Test Summary

- **Selected Configuration (Option A):** `DecisionTreeClassifier(criterion="gini", max_depth=20, min_samples_split=2, min_samples_leaf=1, class_weight=None, random_state=42)`
- **Pre-test Selection Rule:** Best Validation F1 (`0.9654`) and Attack Recall (`0.9669`) within `FPR <= 8%` (`0.0772` on validation).
- **Official Test Set (`82,332` records):**
  - **Accuracy:** `0.8698` | **Precision:** `0.8302` | **Attack Recall:** `0.9599` | **F1-score:** `0.8903`
  - **False Positive Rate:** `0.2405` | **ROC-AUC:** `0.8972` | **PR-AUC:** `0.8657` | **Train Time:** `2.8109s`

---

## Key Deliverables for Report & Team Integration

- **Full Individual Report:** [report.md](report.md)
- **RQ1 Summary Table:** [results/rq1_summary.csv](results/rq1_summary.csv)
- **Aligned Test Predictions (`y_true`, `y_pred`, `y_prob`, `attack_cat`):** [results/test_predictions.csv](results/test_predictions.csv)
- **RQ2 Feature Relevance (`n_repeats=10`, Attack F1):** [results/rq2_permutation_importance_top10.csv](results/rq2_permutation_importance_top10.csv) & [results/rq2_builtin_importance_top10.csv](results/rq2_builtin_importance_top10.csv)
- **RQ3 Per-Category Recall (9 Attack Types):** [results/rq3_category_recall.csv](results/rq3_category_recall.csv)
