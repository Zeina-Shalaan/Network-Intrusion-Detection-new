# Logistic Regression for Network Intrusion Detection — Submission Package

This folder contains the complete Logistic Regression workstream for the UNSW-NB15 intrusion detection project.

## For Reviewers & Submissions

### Main Documents

- **`PROJECT_REPORT.md`** ← **Start here.** Full project report with all findings and references to graphics.
- **`LR_readme.md`** ← Compact technical summary (folder layout, how to run, all result tables).
- **`LR_SURVIVAL_GUIDE.md`** ← Quick reference for the discussion (Part 0 = one-paragraph summary, Part 3 = likely Q&A, Part 4 = 60-second pitch).

### Reproducibility

Run from the repository root with the root `.venv` (Python 3.11.9, `RANDOM_STATE = 42`):

```powershell
# Final model: full training set, threshold 0.5 (used in the 4-model team comparison)
.\.venv\Scripts\python.exe Logistic_Reg\src\logistic_regression_full_train.py

# Threshold study: 80% split, validation-tuned threshold 0.3
.\.venv\Scripts\python.exe Logistic_Reg\src\train.py      # ~20 min (liblinear L1 fits are slow)
.\.venv\Scripts\python.exe Logistic_Reg\src\evaluate.py   # ~1 min
```

Outputs go to `results/` and `saved_model/`.

## Final Results (official test set, threshold 0.5)

Final model = `C=100, L2, class_weight="balanced"`, retrained on the **full 175,341-row training set**, evaluated once on the 82,332-row official test set at the **default 0.5 threshold**. All four team models are compared at 0.5, so this is the LR result used in `../comparison/`.

| Metric | Value |
|--------|-------|
| **Accuracy** | **83.9%** |
| **Recall (% attacks caught)** | **93.3%** |
| **Precision (% alarms that are real)** | **80.6%** |
| **False-Alarm Rate (FPR)** | **27.6%** |
| **F1-Score** | **0.865** |
| **ROC-AUC** | **0.957** |
| **PR-AUC** | **0.968** |
| **Training time** | **28.7 s** |
| **Top driver** | `proto` (validation permutation importance 0.153 PR-AUC drop) |
| **Hardest category** | Fuzzers (70.0% recall) |

Confusion matrix: TN 26,790 · FP 10,210 · FN 3,036 · TP 42,296.

### Threshold study (secondary)

The same configuration trained on the 80% split, with the threshold tuned on validation for max F1 (→ 0.3), gives recall 97.8%, FPR 38.6%, F1 0.853 on test. It catches more attacks (Fuzzers 70% → 93%) but adds ~4,000 false alarms and lowers F1, so the final reported model stays at 0.5.

## Key Visualizations

| File | What It Shows | Key Takeaway |
|------|---|---|
| `results/lr_final_test_confusion_matrix.png` | Test confusion matrix at 0.5 | 3,036 missed attacks, 10,210 false alarms |
| `results/lr_final_test_roc_curve.png` | Test ROC curve | ROC-AUC 0.957 |
| `results/lr_final_test_pr_curve.png` | Test Precision-Recall curve | PR-AUC 0.968, well above chance (0.55) |
| `results/lr_final_threshold_tradeoff.csv` | Test metrics at thresholds 0.3→0.9 | F1 peaks at 0.7 (0.884); reported only, not used to choose |
| `results/lr_c_sweep.png` | Validation PR-AUC / FPR vs. C | Plateau from C ≥ 0.1 |
| `results/lr_coefficients.png` | Top 15 coefficients (selected config, 80% split) | `proto_tcp` (−56.6) and `state_RST` (+43.6) dominate |
| `results/lr_permutation_importance.png` | Validation feature importance (PR-AUC drop) | `proto`, `dttl`, `state` are the top three |
| `results/lr_final_test_per_category_recall.csv` | Recall per attack category | Generic 99.7%, Fuzzers 70.0% |

## Model Configuration

- **Algorithm:** Logistic Regression (scikit-learn)
- **C:** 100 (weak regularization; the data is large enough that underfitting was the bigger risk)
- **Penalty:** L2 (same score as L1, ~5× faster)
- **Class weight:** balanced (attacks are the majority, so this down-weights attacks → fewer false alarms)
- **Solver:** liblinear, `max_iter=2000`, `random_state=42`
- **Selection metric:** validation PR-AUC (0.9926)
- **Decision threshold:** 0.5 (shared by all four team models)
- **Final training data:** full training set (175,341 rows), after selection on the 80/20 split

## Data Contract

- **Training set:** 175,341 rows, 68% attack
- **Test set:** 82,332 rows, 55% attack (used once, for final evaluation only)
- **Validation split (for selection):** 80/20 stratified, seed 42 (140,272 / 35,069)
- **Raw features:** 42 (39 numeric, 3 categorical)
- **Encoded features:** 192 (after one-hot encoding)
- **Excluded:** `id` (leaks row order), `label` (target), `attack_cat` (kept only for per-category analysis)

## Limitations to Mention

1. **False-alarm rate 27.6%.** 10,210 of 37,000 normal flows are flagged. Raising the threshold to 0.7 would cut FPR to 8.6% (recall 84.8%), but that choice must be made on validation against an agreed FPR budget, not read off the test set.
2. **Fuzzers are hard (70.0% recall).** Fuzzing traffic overlaps normal traffic and a linear boundary can't separate them; the tree-based models do better here.
3. **dttl may not generalize.** It's a suspected UNSW-NB15 testbed artifact.
4. **Validation is optimistic.** Prior shift (68% → 55% attacks) and 42.4% duplicate training rows make validation scores higher than test.

## Team Comparison (all at threshold 0.5, from `../comparison/comparison_table.csv`)

| Model | F1 | Recall | FPR | PR-AUC | Train time |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.865** | **0.933** | **0.276** | **0.968** | **28.7 s** |
| Decision Tree | 0.890 | 0.960 | 0.241 | 0.866 | 2.8 s |
| SVM | 0.853 | 0.986 | 0.399 | 0.965 | 27.6 s |
| Random Forest | 0.894 | 0.986 | 0.271 | 0.983 | 349.7 s |

LR has the second-best ranking quality (PR-AUC) after Random Forest but the lowest attack recall, because of Fuzzers.

## For the Discussion

**Opening line:**
"We built a Logistic Regression model on UNSW-NB15. At the default 0.5 threshold it catches 93.3% of attacks with a 27.6% false-alarm rate and F1 0.865, and it trains in under 30 seconds."

**Key strength:**
"Ranking quality is strong (PR-AUC 0.968), so the threshold can trade false alarms against recall across a wide range, and every coefficient is readable."

**Key limitation:**
"A linear boundary can't separate Fuzzers from normal traffic (70% recall). That's where the tree-based models win."

---

## File Organization

```
Logistic_Reg/
├── PROJECT_REPORT.md              ← Full report (start here)
├── SUBMISSION_README.md           ← This file
├── LR_readme.md                   ← Compact technical summary
├── LR_SURVIVAL_GUIDE.md           ← Discussion quick reference
├── data/analysis/                 ← Row-aligned attack_cat files for per-category analysis
├── src/
│   ├── eda.py                               ← EDA + attack_cat export
│   ├── preprocessing.py                     ← StandardScaler + OneHotEncoder
│   ├── logistic_regression_full_train.py    ← FINAL: grid search, full-train fit, test at 0.5
│   ├── train.py                             ← Threshold study: grid + validation threshold tuning
│   └── evaluate.py                          ← Threshold study: test evaluation at 0.3
├── saved_model/                   ← Fitted models (.joblib, gitignored) + metadata/config JSON
└── results/
    ├── lr_final_*                 ← Final model (full train, 0.5): metrics, predictions, CM, ROC/PR, per-category
    ├── logistic_regression_experiments.csv, lr_c_sweep.png   ← Grid search
    ├── lr_class_weighting_category_comparison.csv            ← Default vs balanced (validation)
    ├── lr_coefficients.*, lr_permutation_importance.*        ← Feature relevance (csv + png)
    └── metrics.json, threshold_*.csv, per_category_recall.*  ← Threshold study (80% split, 0.3)
```

## Questions Before Submission?

1. **"Why threshold 0.5, not the tuned 0.3?"** All four team models are compared at 0.5 so the comparison is fair. Also, the 0.3 picked on validation lowered test F1 (0.865 → 0.853) and raised FPR to 38.6%.
2. **"Is 27.6% FPR acceptable?"** It depends on the operations team. At 0.7 it would be 8.6%. The threshold should be set on validation against an agreed FPR budget.
3. **"Why retrain on the full training set?"** Hyperparameters were chosen on the 80/20 split. Retraining the chosen configuration on all 175,341 rows uses all available data, and the test set is still untouched until the final evaluation.
4. **"Did you overfit?"** No. Validation PR-AUC plateaus from C ≥ 0.1. The validation-to-test gap comes from prior shift, distribution shift and duplicates, not model complexity.
5. **"Why not remove duplicates?"** The official benchmark split is kept unchanged so results stay comparable; this is documented as a limitation.
