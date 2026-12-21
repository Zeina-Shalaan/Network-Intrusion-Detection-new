# Network Intrusion Detection using Logistic Regression
## Project Report — UNSW-NB15 Binary Classification

**Author:** Logistic Regression Workstream
**Date:** December 2026
**Dataset:** UNSW-NB15 (Australian Centre for Cyber Security)
**Goal:** Build an interpretable binary classifier to distinguish normal network traffic from attack traffic.

---

## Executive Summary

We built a Logistic Regression model on UNSW-NB15 to predict whether individual network connections are attacks or normal traffic. Hyperparameters were chosen on an 80/20 validation split (by PR-AUC), and the chosen configuration (`C=100`, L2, `class_weight="balanced"`) was then **retrained on the full 175,341-row training set** and evaluated once on the official test set at the **default 0.5 threshold**, the threshold all four team models share.

On the test set the final model catches **93.3% of attacks**, flags **27.6% of normal flows** as false alarms, and reaches **F1 = 0.865**, **ROC-AUC = 0.957**, **PR-AUC = 0.968**, training in **28.7 seconds**.

Ranking quality is strong, so the model is a good fast, transparent baseline. Its main weakness is **Fuzzers (70.0% recall)**, whose traffic overlaps normal traffic too much for a linear boundary. Rare categories (Worms, Shellcode, Backdoor) are detected well. A separate threshold study shows that lowering the threshold to 0.3 lifts Fuzzers to 92.7% and overall recall to 97.8%, but raises the false-alarm rate to 38.6% and lowers F1.

---

## 1. Project Overview

### 1.1 Why Logistic Regression?

1. **Interpretability.** Each learned coefficient tells you how much a network feature "votes" for attack vs. normal. In security, being able to explain an alert matters as much as catching the attack.
2. **Speed.** It trains in seconds, so it's a good reference point for the team's tree-based and kernel-based models.
3. **Requires scaled inputs.** Standardizing features forces good preprocessing and stops one huge-valued column from drowning out the rest.

Logistic Regression learns a weighted sum of the scaled features and squashes it through the sigmoid function to get a probability. If that probability is ≥ the decision threshold (0.5 for the final model), we predict "Attack"; otherwise "Normal."

### 1.2 Dataset: UNSW-NB15

| Aspect | Details |
|--------|---------|
| **Train rows** | 175,341 (68% attack) |
| **Test rows** | 82,332 (55% attack) |
| **Raw features** | 42 (39 numeric, 3 categorical) |
| **Encoded features** | 192 (after one-hot encoding) |
| **Validation split** | 80/20 stratified, seed 42 (140,272 / 35,069), used for selection only |
| **Final training data** | Full training set (175,341 rows) |

The prior shift from 68% attacks in training to 55% in testing means test precision will look worse than validation precision at any fixed threshold.

---

## 2. Data Preparation

### 2.1 Feature Decisions

We excluded three columns:

- **id**: row numbers. Labels jump from 0 to 1 across id deciles, so the column encodes row order and leaks the label. Removed.
- **label**: the target.
- **attack_cat**: the attack type. Never fed to the model (binary task); kept row-aligned for per-category analysis.

This leaves 42 raw features: 39 numeric (duration, bytes, packets, TTLs, loads, jitter, TCP timings, connection counters) and 3 categorical (`proto`, `service`, `state`).

### 2.2 Preprocessing Pipeline

**Numeric features:** `StandardScaler`. Logistic Regression computes a weighted sum; without scaling, columns in the millions (bytes) dominate columns around 60 (TTL), the solver converges badly, and regularization penalizes features unevenly.

**Categorical features:** `OneHotEncoder(handle_unknown="ignore")`. One-hot avoids fake orderings (tcp=1, udp=2 would imply udp > tcp); `ignore` maps unseen test categories to all-zero rows instead of crashing.

**Result:** 192 features after encoding (frozen in `saved_model/feature_metadata.json`).

### 2.3 No Leakage

The preprocessor lives inside the scikit-learn `Pipeline`, so it is **fit only on the data the model is trained on** (the 80% split during selection, the full training set for the final model) and only applied to validation and test. The test set is never used for fitting, selection or threshold choice.

---

## 3. Model Selection: Grid Search on Validation

### 3.1 Hyperparameter Grid

A 6 × 2 × 2 = 24-model grid, each scored on validation; the test set is not loaded during this phase.

| Hyperparameter | Values | Meaning |
|---|---|---|
| **C** | 0.001, 0.01, 0.1, 1, 10, 100 | Inverse regularization strength. Small = strong penalty (simpler model); large = weak. |
| **Penalty** | L1, L2 | L1 (Lasso) can zero out coefficients (feature selection). L2 (Ridge) shrinks all coefficients. |
| **Class weight** | default, balanced | `balanced` re-weights classes inversely to frequency. Attacks are the majority (68%), so `balanced` down-weights attacks. |

**Selection metric: validation PR-AUC.** It is threshold-free and measures how well the model ranks attacks above normal traffic; accuracy is threshold-dependent and misleading under imbalance.

### 3.2 Baseline

sklearn defaults (`C=1`, L2, no weighting), validation, threshold 0.5: Accuracy 0.936, Precision 0.924, Recall 0.988, F1 0.955, FPR 0.174, ROC-AUC 0.984, PR-AUC 0.992.

### 3.3 Key Findings from the Grid

**Effect of C:** Very strong regularization (C=0.001) hurts (PR-AUC 0.986). From C=0.1 onwards scores plateau (0.992–0.993). No sign of overfitting even at C=100 — 140k rows is plenty for 192 features in a linear model (`results/lr_c_sweep.png`).

**L1 vs. L2:** L1 at C=1 keeps only 63 of 192 coefficients with no loss in PR-AUC, but L1 fits take 2–5 minutes vs. ~30 s for L2. L2 wins on speed for the same score.

**Class weighting** (C=100, L2, validation, threshold 0.5): `balanced` cuts FPR from 16.6% to 10.3% and lowers recall from 98.8% to 94.9%. PR-AUC barely changes (0.9922 → 0.9926), so weighting mainly **shifts the decision boundary**, not the ranking.

### 3.4 Selected Configuration

**C=100, L2, balanced** (validation PR-AUC 0.9926; validation at 0.5: Precision 0.952, Recall 0.949, F1 0.951, FPR 0.103).

```python
LogisticRegression(C=100, penalty="l2", class_weight="balanced",
                   solver="liblinear", max_iter=2000, random_state=42)
```

The margin over neighbouring configurations is in the third decimal, so L2 + balanced was also preferred for speed and for the lowest validation false-alarm rate.

---

## 4. Final Training

The selected configuration was retrained on the **full training set (175,341 rows)** with `logistic_regression_full_train.py` (training time 28.7 s), then evaluated once on the official test set at threshold **0.5**. The full pipeline (preprocessor + classifier) is saved as `saved_model/logistic_regression_final.joblib`, and the configuration in `results/lr_final_model_configuration.json`.

**Why 0.5?** The team compares all four models (LR, Decision Tree, SVM, Random Forest) at the same default threshold so the comparison is fair. The threshold study in §8 shows what moving it costs and gains.

---

## 5. Final Results on the Official Test Set

### 5.1 Headline Metrics (threshold 0.5)

| Metric | Value | Interpretation |
|--------|-------|---|
| **Accuracy** | 83.9% | 83.9% of all rows classified correctly |
| **Precision** | 80.6% | When we raise an alarm, 80.6% are real attacks |
| **Recall** | **93.3%** | We catch 93.3% of all attacks (3,036 missed) |
| **F1-Score** | 0.865 | Harmonic mean of precision and recall |
| **False-Positive Rate** | 27.6% | 27.6% of normal traffic flagged (10,210 false alarms) |
| **ROC-AUC** | 0.957 | Ranks a random attack above a random normal 95.7% of the time |
| **PR-AUC** | 0.968 | Strong ranking quality; chance level is 0.55 (the attack rate) |
| **Training time** | 28.7 s | Full training set |

Plots: `results/lr_final_test_confusion_matrix.png`, `results/lr_final_test_roc_curve.png`, `results/lr_final_test_pr_curve.png`.

### 5.2 Confusion Matrix

```
                 Predicted Normal   Predicted Attack
Actual Normal        26,790 (TN)       10,210 (FP)
Actual Attack         3,036 (FN)       42,296 (TP)
```

37,000 normal + 45,332 attacks = 82,332 test rows.

- Recall = 42,296 / 45,332 = **0.933**
- Precision = 42,296 / 52,506 = **0.806**
- FPR = 10,210 / 37,000 = **0.276**
- Accuracy = (26,790 + 42,296) / 82,332 = **0.839**

Per class (`results/lr_final_classification_report.csv`): Normal precision 0.898 / recall 0.724; Attack precision 0.806 / recall 0.933.

### 5.3 Validation vs. Test (threshold 0.5)

| Metric | Validation | Test | Gap |
|--------|-------|-------|-------|
| Precision | 95.2% | 80.6% | −14.6 pp |
| Recall | 94.9% | 93.3% | −1.6 pp |
| FPR | 10.3% | 27.6% | +17.3 pp |
| F1 | 0.951 | 0.865 | −0.086 |
| ROC-AUC | 0.985 | 0.957 | −0.028 |

**Three reasons for the gap:**

1. **Prior shift.** Attacks drop from 68% (train) to 55% (test), so the same error rates cost more precision.
2. **Distribution shift in normal traffic.** The official train and test files were not drawn from the same pool; test normal traffic is harder (FPR almost triples). Recall barely moves, so attack detection itself transfers well.
3. **Duplicates.** 42.4% of training rows are duplicates. A random 80/20 split shares them between train and validation, making validation optimistic.

### 5.4 Team Comparison (all models at 0.5, `../comparison/comparison_table.csv`)

| Model | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC | Train time |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.839** | **0.806** | **0.933** | **0.865** | **0.276** | **0.957** | **0.968** | **28.7 s** |
| Decision Tree | 0.870 | 0.830 | 0.960 | 0.890 | 0.241 | 0.897 | 0.866 | 2.8 s |
| SVM | 0.813 | 0.752 | 0.986 | 0.853 | 0.399 | 0.954 | 0.965 | 27.6 s |
| Random Forest | 0.871 | 0.817 | 0.986 | 0.894 | 0.271 | 0.979 | 0.983 | 349.7 s |

LR has the second-best threshold-free ranking (PR-AUC, ROC-AUC) after Random Forest, but the lowest attack recall at 0.5, almost entirely because of Fuzzers (§7).

---

## 6. What Drives Predictions?

### 6.1 Top Coefficients (log-odds, selected config fit on the 80% split, `results/lr_coefficients.csv`, `results/lr_coefficients.png`)

Positive = pushes towards attack; negative = towards normal.

| Feature | Coefficient | Interpretation |
|---------|-------------|---|
| `proto_tcp` | −56.6 | TCP connections lean normal. |
| `state_RST` | +43.6 | Connections ending in a reset are very attack-like (scans, failed exploits). |
| `dttl` | +28.0 | High destination TTL is a strong attack signal in UNSW-NB15 (testbed-linked). |
| `dload` | −17.0 | High destination throughput suggests real two-way traffic (normal). |
| `dpkts` | +16.5 | Many destination packets, given the other features, leans attack. |
| `proto_igmp` | −13.8 | IGMP leans normal. |
| `dloss` | −11.7 | Destination-side packet loss is associated with normal traffic. |
| `state_CON` | −10.3 | Completed connections lean normal. |

**Caveat:** at C=100 (weak regularization) the one-hot coefficients are not uniquely determined — each categorical column's dummies always sum to one, so they can trade weight with each other and the intercept. Trust signs and ranking, not exact sizes. Permutation importance does not have this problem.

### 6.2 Permutation Importance (validation, PR-AUC drop, `results/lr_permutation_importance.csv`, `results/lr_permutation_importance.png`)

Each raw column is shuffled before encoding (so `proto`, `service`, `state` count as one feature each), 5 repeats.

| Rank | Feature | PR-AUC Drop |
|------|---------|------------|
| 1 | `proto` | 0.153 |
| 2 | `dttl` | 0.111 |
| 3 | `state` | 0.069 |
| 4 | `service` | 0.032 |
| 5 | `dpkts` | 0.032 |
| 6 | `dloss` | 0.031 |
| 7 | `dload` | 0.021 |
| 8 | `dmean` | 0.014 |
| 9 | `ct_state_ttl` | 0.011 |
| 10 | `ct_src_dport_ltm` | 0.009 |

**Story:** the model relies on **what kind of connection it is** (protocol, state, service) and **destination-side behaviour** (dttl, dpkts, dloss, dload). For the team comparison, an attack-F1-based permutation importance is in `../comparison/permutation_importance.csv` (same top four).

**Red flag on `dttl`:** it is a suspected UNSW-NB15 testbed artifact (tied to how attack hosts were configured) and may not carry over to real networks.

---

## 7. Per-Category Breakdown (RQ3)

`attack_cat` was kept aside (not fed to the model) to see which attack types are caught.

### 7.1 Recall by Attack Category (test set)

| Category | Test rows | Final model (full train, 0.5) | Threshold study (80% split, 0.3) |
|----------|------------|--------|---------|
| Worms *(rarest)* | 44 | 93.2% (41/44) | 97.7% |
| Shellcode | 378 | 95.2% (360/378) | 98.9% |
| Backdoor | 583 | 98.6% (575/583) | 99.0% |
| Analysis | 677 | 91.4% (619/677) | 91.4% |
| Reconnaissance | 3,496 | 97.5% (3,408/3,496) | 99.7% |
| DoS | 4,089 | 96.3% (3,937/4,089) | 98.1% |
| **Fuzzers** | 6,062 | **70.0%** (4,245/6,062) | **92.7%** |
| Exploits | 11,132 | 92.5% (10,300/11,132) | 96.6% |
| Generic | 18,871 | 99.7% (18,811/18,871) | 99.9% |
| *Normal (FPR)* | 37,000 | 27.6% | 38.6% |

Source: `results/lr_final_test_per_category_recall.csv` and `results/per_category_recall.csv`.

### 7.2 Key Insights

1. **Rare categories are detected well.** Worms (44 rows) 93.2%, Shellcode 95.2%, Backdoor 98.6%. The big categories (Generic, Exploits) did not swamp them.
2. **Rarity does not predict difficulty.** Fuzzers, with 6,062 test rows, is by far the hardest (70.0%), accounting for 1,817 of the 3,036 missed attacks (60%). Fuzzing traffic is malformed but normal-looking and sits on the wrong side of a linear boundary.
3. **Class weighting mainly shifts the threshold.** On validation at a shared 0.5 threshold, `balanced` cut Fuzzers recall by 20 pp vs. default weighting (`results/lr_class_weighting_category_comparison.csv`). When each weighting used its own tuned threshold, per-category recall differed by ≤ 2.3 pp. On this data, correcting the imbalance mostly acts as a threshold shift.
4. **Fuzzers is the threshold-sensitive category.** Lowering the threshold to 0.3 raises Fuzzers by 23 pp but every other category by ≤ 4.5 pp — Fuzzers scores sit just below 0.5.

---

## 8. The Precision-Recall Trade-Off (threshold study)

### 8.1 Final Model at Different Thresholds (test, `results/lr_final_threshold_tradeoff.csv`)

| Threshold | Precision | Recall | F1 | FPR | False Alarms | Missed Attacks |
|-----------|-----------|--------|-------|-------|------|------|
| 0.3 | 75.6% | 97.9% | 0.853 | 38.6% | 14,299 | 962 |
| 0.4 | 77.1% | 96.1% | 0.856 | 35.0% | 12,961 | 1,746 |
| **0.5 (reported)** | **80.6%** | **93.3%** | **0.865** | **27.6%** | **10,210** | **3,036** |
| 0.6 | 86.3% | 89.6% | 0.879 | 17.5% | 6,474 | 4,703 |
| 0.7 | 92.4% | 84.8% | **0.884** | 8.6% | 3,177 | 6,888 |
| 0.8 | 97.7% | 78.0% | 0.867 | 2.3% | 847 | 9,964 |
| 0.9 | 99.3% | 72.2% | 0.836 | 0.6% | 220 | 12,603 |

### 8.2 Validation-Tuned Threshold (80% split, `train.py` / `evaluate.py`)

As a separate study we swept the threshold 0.1–0.9 on **validation** and picked max F1: **0.3** for the balanced model (validation F1 0.956), 0.5 for the default-weight twin. On test the 0.3 model gives Accuracy 0.814, Precision 0.756, Recall 0.978, F1 0.853, FPR 0.386 (`results/metrics.json`, TN 22,713 / FP 14,287 / FN 995 / TP 44,337).

Compared with the final model at 0.5, it catches ~2,000 more attacks but adds ~4,000 false alarms, and test F1 *drops* (0.865 → 0.853). Why max-F1 chose a low threshold: F1 is computed on the attack class, which is 68% of validation rows, so false alarms on the small normal class barely dent it. On test, where normal traffic is 45% and harder, the same move costs more. That is why the final model keeps 0.5.

### 8.3 How to Read This

- **Recall-first (0.3–0.4):** almost no attack slips through; ~13–14k false alarms. Suits a first-stage filter feeding a second system.
- **Default (0.5):** the shared team operating point.
- **Steepest trade-off (0.5–0.7):** FPR drops from 27.6% to 8.6% while recall falls from 93.3% to 84.8%.
- **Precision-first (0.8–0.9):** alerts are 98–99% real but 22–28% of attacks are missed. Suits automatic blocking.

Test F1 peaks at **0.7** (0.884), but that is observed on test and cannot be used to choose the threshold. A deployment should pick it on validation against an agreed FPR budget.

---

## 9. Limitations & What We'd Do Differently

### 9.1 Limitations

1. **False-alarm rate.** 27.6% at 0.5 (10,210 alerts on 37,000 normal flows) — alert fatigue in practice.
2. **Linear boundary.** Cannot separate Fuzzers from normal traffic (70.0% recall); tree models do better.
3. **Duplicates not removed.** 42.4% of training rows are duplicates, making validation optimistic. Kept to leave the official benchmark unchanged.
4. **Prior and distribution shift.** Thresholds tuned on validation (68% attacks) over-flag normal test traffic (55% attacks).
5. **One-hot coefficients ambiguous** at C=100. Trust signs and ranking, and permutation importance.
6. **Rare-category uncertainty.** Worms has only 44 test rows, so its recall carries roughly ±7 pp sampling uncertainty.
7. **dttl may not generalize** beyond the UNSW-NB15 testbed.

### 9.2 What We'd Change

- **FPR-budget threshold.** Agree a maximum false-alarm rate, then choose the highest-recall threshold on validation that meets it, instead of max F1 or a fixed 0.5.
- **Feature engineering** to help separate Fuzzers, and checking that `dttl`/`sttl` signals hold on other data.
- **Use LR as the fast, interpretable baseline** and rely on the tree-based models for the overlapping cases.

---

## 10. What the Model Does Well

1. **Fast and transparent.** Trains in under 30 s on 175k rows; every coefficient is readable.
2. **Strong ranking.** PR-AUC 0.968 (second in the team), so the threshold can trade false alarms for recall over a wide range.
3. **Rare categories not ignored.** Worms, Shellcode and Backdoor are detected at 93–99%.
4. **Honest evaluation.** Selection on validation only, test used once; the validation-to-test gap is reported and explained.

---

## 11. Conclusion

Logistic Regression is a solid, interpretable baseline for intrusion detection on UNSW-NB15. The final model (C=100, L2, balanced, retrained on the full training set) catches 93.3% of attacks at a 27.6% false-alarm rate with F1 0.865 at the shared 0.5 threshold. Its ranking quality (PR-AUC 0.968) is strong, so the operating point can be moved to suit the operations team — a validation-tuned 0.3 catches 97.8% of attacks at a 38.6% FPR.

Predictions are driven by **the type of connection** (protocol, state, service) and **destination-side behaviour** (dttl, dpkts, dload). Rare attack categories are detected well. The main limitation is that a linear boundary cannot separate Fuzzers from normal traffic; the tree-based models handle this better.

---

## Appendix: Technical Details

### A.1 Pipeline

```python
preprocessor = ColumnTransformer([
    ("numerical", StandardScaler(), numerical_features),        # 39 columns
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     ["proto", "service", "state"]),
])
model = Pipeline([("preprocessor", preprocessor),
                  ("classifier", LogisticRegression(C=100, penalty="l2",
                       class_weight="balanced", solver="liblinear",
                       max_iter=2000, random_state=42))])
```

### A.2 Selection Split

```python
train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
# 140,272 training rows, 35,069 validation rows (selection only)
# Final model: model.fit(X_full_train, y_full_train)  # 175,341 rows
```

### A.3 Output Files

| File | Purpose |
|------|---------|
| `saved_model/logistic_regression_final.joblib` | Final pipeline (preprocessor + LR), full train |
| `results/lr_final_model_configuration.json` | Final hyperparameters, threshold 0.5, split details |
| `results/lr_final_test_metrics.csv` | Final test metrics + training time |
| `results/lr_final_test_predictions.csv` | Per-row test predictions and probabilities (used by `../comparison/`) |
| `results/lr_final_confusion_matrix.csv` / `.png` | Final confusion matrix |
| `results/lr_final_classification_report.csv` | Per-class precision/recall |
| `results/lr_final_test_roc_curve.png`, `lr_final_test_pr_curve.png` | Final ROC and PR curves |
| `results/lr_final_threshold_tradeoff.csv` | Final model at thresholds 0.3–0.9 (test) |
| `results/lr_final_test_per_category_recall.csv` | Per-category recall, final model |
| `results/logistic_regression_experiments.csv`, `lr_c_sweep.png` | 24-model grid search |
| `results/lr_baseline_per_category_recall.csv` | Baseline per-category recall (validation) |
| `results/lr_class_weighting_category_comparison.csv` | Default vs balanced per category (validation) |
| `results/lr_coefficients.csv` / `.png` | Learned coefficients (selected config, 80% split) |
| `results/lr_permutation_importance.csv` / `.png` | Validation permutation importance |
| `results/metrics.json`, `threshold_tuning_validation.csv`, `threshold_tradeoff.csv`, `per_category_recall.csv` | Threshold study (80% split, 0.3) |

---

## References

1. Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems. MilCIS 2015.
2. Scikit-Learn. Logistic Regression documentation. https://scikit-learn.org/
3. Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861–874.
