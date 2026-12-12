# Logistic Regression for Network Intrusion Detection (UNSW-NB15)

**Goal:** a binary classifier that tells normal network traffic (label 0) from attack traffic (label 1), built with Logistic Regression (LR) and evaluated on the official UNSW-NB15 test set.

This document walks through everything that was done: research, EDA, preprocessing, the experiments, the final model, the test-set results, and what we learned from them.

---

## 1. Project layout

```
Logistic_Reg/
├── data/
│   ├── UNSW_NB15_training-set.csv      # official train (175,341 rows)
│   ├── UNSW_NB15_testing-set.csv       # official test  (82,332 rows)
│   └── analysis/                       # cleaned attack_cat, row-aligned (analysis only)
├── research/notes.md                   # research + EDA decisions log
├── notebooks/eda.ipynb                 # exploratory data analysis
├── notebooks/02_logistic_regression_training.ipynb  # whole workflow in one notebook (baseline → grid → final model → test)
├── src/
│   ├── preprocessing.py                # encoder/scaler, fit on train only
│   ├── train.py                        # 24-model experiment grid + final model
│   └── evaluate.py                     # all test-set metrics, plots, analyses
├── saved_model/
│   ├── preprocessor.joblib             # fitted ColumnTransformer
│   ├── logistic_regression.joblib      # final model
│   ├── logistic_regression_alt_weight.joblib  # same model, other class weighting
│   ├── feature_metadata.json           # exact post-encoding feature list
│   └── selected_config.json            # chosen hyperparameters + validation scores
└── results/                            # every table and figure referenced below
```

**How to reproduce:**

```bash
cd src
python train.py      # ~20 min (liblinear L1 fits at large C are the slow part)
python evaluate.py   # ~1 min
```

Dependencies: `pip install -r requirements.txt`. Seed = 42 everywhere.

**Notebook version:** `notebooks/02_logistic_regression_training.ipynb` runs the same steps in one place. It uses the same layout as the team's Random Forest notebook. It retrains the chosen configuration on the **full** training set (all 175,341 rows) and saves one pipeline that holds both the preprocessing and the model: `saved_model/logistic_regression_final.joblib`. Its output files start with `lr_` in `results/`. The test scores are almost identical to `evaluate.py`: accuracy 0.839 vs 0.840, PR-AUC 0.968 for both, false-positive rate 0.276 vs 0.273.

---

## 2. Algorithm research (summary)

LR models the log-odds of "attack" as a weighted sum of the features and passes it through a sigmoid to get a probability. We chose it as a baseline because:

- **It is interpretable.** Each coefficient says how much a feature pushes towards "attack" or "normal".
- **It is fast and stable.** It trains in seconds and is a good reference point for the team's other models.
- **It needs scaled inputs.** Regularisation penalises all coefficients equally, so features must be on the same scale. That is why we standardise.

The knobs we tuned:

| Hyperparameter | Meaning |
|---|---|
| `C` | Inverse regularisation strength. Small C = strong penalty and a simpler model; large C = weak penalty. |
| `penalty` | **L2** shrinks all weights smoothly. **L1** can push weights to exactly 0, which acts as feature selection. |
| `class_weight` | `default` weighs every row equally. `balanced` re-weights the classes so each one contributes equally to the loss. |

Solver: `liblinear`. It supports both L1 and L2 for binary problems.

---

## 3. EDA findings (from `notebooks/eda.ipynb`)

| Check | Finding | Decision |
|---|---|---|
| Class balance | Train is **68.1% attack**, test is **55.1% attack** | Prior shift: precision on validation will look better than on test (see §8) |
| Missing values / ±inf | None in train or test | No imputation needed |
| `id` column | Strictly increasing, and label jumps from 0 → 1 across id deciles | **Dropped**: it reflects row order (leakage), not traffic |
| `attack_cat` | Category labels (Generic, Exploits, Worms, …) | **Not a feature.** Kept aside, row-aligned, for the per-category analysis only |
| Duplicates | 42.4% of training feature vectors are duplicates | Kept (documented as a limitation; the official test set must stay unchanged) |
| Rare categories | Worms = 44 test rows, Shellcode = 378 | Watch recall on these specifically |

**Feature set (42 raw features):** 39 numeric traffic statistics (duration, bytes, packets, TTLs, loads, jitter, TCP timings, connection counters, …) plus 3 categorical features (`proto`, `service`, `state`).

---

## 4. Preprocessing (`src/preprocessing.py`)

- **Numeric (39):** `StandardScaler`, so each feature has mean 0 and std 1.
- **Categorical (3):** `OneHotEncoder(handle_unknown="ignore")`. A protocol or state that appears only in the test set becomes an all-zero row instead of crashing.
- **Result:** **192 features** after encoding (the full list is in `saved_model/feature_metadata.json`).
- **No leakage:** the preprocessor is **fit only on the 80% training split** and only *applied* to validation and test data. The notebook contains a self-test that proves this (scaler means change when validation rows are added, so validation was not used in fitting).
- **Validation split:** 80/20, stratified on the label, seed 42. That gives 140,272 training rows and 35,069 validation rows.

---

## 5. Hyperparameter experiments (`src/train.py`)

### 5.0 Initial baseline

Before tuning, we trained a plain baseline with scikit-learn's defaults: C=1, L2, no class weighting. It was trained on the 80% training split and scored on the validation split.

| Metric | Value |
|---|---:|
| Accuracy | 0.936 |
| Precision | 0.924 |
| Recall | 0.988 |
| F1 | 0.955 |
| False-positive rate | 0.174 |
| ROC-AUC | 0.984 |
| PR-AUC | 0.992 |

Confusion matrix: TN 9,248 · FP 1,952 · FN 279 · TP 23,590.

The baseline already ranks traffic well (PR-AUC 0.992). Its weakness is false alarms: 17% of normal traffic is flagged as an attack. Tuning C and the penalty barely changes PR-AUC (see 5.1–5.2). Balanced weighting is what cuts the false-positive rate to about 10% (5.3). Fuzzers is the hardest category even for the baseline, with recall 0.951.

We ran a full grid: **6 values of C × 2 penalties × 2 class weightings = 24 models**. Each was scored on the validation split, never on the test set.

**Selection metric: validation PR-AUC.** It does not depend on a threshold, and it measures how well the model ranks attacks above normal traffic.

Full log: [`results/hyperparameter_comparison.csv`](results/hyperparameter_comparison.csv)

### 5.1 Effect of C (L2, balanced)

| C | PR-AUC | ROC-AUC | F1 | Precision | Recall | FPR |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 0.9863 | 0.9737 | 0.9486 | 0.9248 | 0.9736 | 0.169 |
| 0.01 | 0.9909 | 0.9818 | 0.9494 | 0.9406 | 0.9585 | 0.129 |
| 0.1 | 0.9916 | 0.9838 | 0.9501 | 0.9473 | 0.9529 | 0.113 |
| 1 | 0.9919 | 0.9845 | 0.9506 | 0.9502 | 0.9509 | 0.106 |
| 10 | 0.9920 | 0.9848 | 0.9504 | 0.9512 | 0.9496 | 0.104 |
| **100** | **0.9925** | **0.9850** | **0.9507** | **0.9518** | **0.9496** | **0.103** |

**Takeaway:** very strong regularisation (C=0.001) clearly hurts. From C=0.1 upwards the curve is almost flat, with differences in the third decimal. The model is **not overfitting** even with weak regularisation: 140k rows and 192 features is plenty of data for a linear model.

### 5.2 L1 vs L2 (validation PR-AUC; non-zero coefficients for L1)

| C | L1 PR-AUC | L1 non-zero coefs | L2 PR-AUC |
|---:|---:|---:|---:|
| 0.001 | 0.9863 | **20 / 192** | 0.9863 |
| 0.01 | 0.9907 | 34 | 0.9909 |
| 0.1 | 0.9918 | 46 | 0.9916 |
| 1 | 0.9920 | 63 | 0.9919 |
| 10 | 0.9920 | 69 | 0.9920 |
| 100 | 0.9924 | 188 | 0.9925 |

(balanced weighting shown; default weighting follows the same pattern)

**Takeaway:** L1 and L2 score practically the same. The interesting part is that **L1 at C=1 uses only 63 of 192 features with no loss in PR-AUC**, and at C=0.001 it keeps just 20. If a smaller, more explainable model is wanted, L1 at C=1 is a good choice. The cost is training time: L1 with liblinear took 2–3.5 minutes per fit, against under 30 seconds for L2.

### 5.3 Default vs balanced class weighting (L2, C=100, validation)

| class_weight | PR-AUC | Precision | Recall | FPR |
|---|---:|---:|---:|---:|
| default | 0.9922 | 0.9266 | **0.9876** | 0.167 |
| balanced | **0.9925** | **0.9518** | 0.9496 | **0.103** |

**Important point:** in UNSW-NB15 the *attack* class is the majority (68%). So `balanced` **down-weights attacks** and up-weights normal traffic. That is the opposite of the usual "help the rare class" story. The result: balanced weighting gives fewer false alarms (FPR 16.7% → 10.3%) and slightly lower attack recall. Ranking quality (PR-AUC) barely changes, because class weighting mostly **moves the decision threshold**.

### 5.4 Selected configuration

**`C=100, penalty=L2, class_weight=balanced`** (see `saved_model/selected_config.json`)

Why this one:
1. It has the highest validation PR-AUC (0.9925). The margin over runners-up is tiny, so in practice any C ≥ 1 is equivalent.
2. L2 trains roughly 5× faster than L1 at the same score.
3. Balanced weighting gave the lowest false-alarm rate on validation at the 0.5 threshold. False alarms are the main operational cost for an IDS.

---

## 6. Final results on the official test set (`src/evaluate.py`)

| Metric | Final model (balanced) | Same model, default weighting |
|---|---:|---:|
| Accuracy | **0.8397** | 0.8142 |
| Precision | **0.8068** | 0.7569 |
| Recall | 0.9320 | **0.9761** |
| F1 | **0.8649** | 0.8526 |
| FPR (normal traffic flagged) | **0.2734** | 0.3842 |
| ROC-AUC | **0.9568** | 0.9566 |
| PR-AUC | **0.9677** | 0.9670 |

**Confusion matrix (final model, threshold 0.5):**

|  | Predicted Normal | Predicted Attack |
|---|---:|---:|
| **Actual Normal** (37,000) | 26,884 (TN) | 10,116 (FP) |
| **Actual Attack** (45,332) | 3,083 (FN) | 42,249 (TP) |

Classification report: [`results/classification_report.txt`](results/classification_report.txt)

Figures:
- Confusion matrix: [`results/confusion_matrix.png`](results/confusion_matrix.png)
- ROC curve: [`results/roc_curve.png`](results/roc_curve.png)
- Precision–Recall curve: [`results/pr_curve.png`](results/pr_curve.png)

**Reading it:** the model catches **93% of attacks**. Its weak point is false alarms: **27% of normal test traffic gets flagged**, compared with 10% on validation. Section 8 explains why.

---

## 7. Security analyses

### 7.1 Precision–Recall curve and the trade-off

PR-AUC = **0.968**, against a chance level of 0.55 (the attack rate in the test set). The table below shows what moving the threshold does on the test set ([`results/threshold_tradeoff.csv`](results/threshold_tradeoff.csv)):

| Threshold | Precision | Recall | FPR | False alarms | Missed attacks |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.749 | 0.997 | 0.410 | 15,174 | 157 |
| 0.3 | 0.756 | 0.978 | 0.386 | 14,287 | 995 |
| **0.5** | **0.807** | **0.932** | **0.273** | **10,116** | **3,083** |
| 0.7 | 0.924 | 0.847 | 0.085 | 3,160 | 6,925 |
| 0.8 | 0.977 | 0.780 | 0.023 | 844 | 9,989 |
| 0.9 | 0.993 | 0.722 | 0.006 | 231 | 12,583 |

**The trade-off in plain terms:**
- **Low threshold (0.1–0.3):** almost no attack slips through, but analysts drown in ~15k false alarms. This suits a first-stage filter whose alerts go on to a second system.
- **High threshold (0.8–0.9):** alerts are almost always real (precision above 97%), but 22–28% of attacks are missed. This suits automatic blocking, where a false positive cuts off legitimate users.
- **Between 0.5 and 0.7, FPR drops from 27% to 8.5% while recall only falls from 93% to 85%.** That is the steepest part of the curve and probably the best operating region.

This table is for discussion only. **The threshold was not tuned on the test set.** Choosing an operating point should be done on validation data, at an FPR budget the team agrees on in advance.

### 7.2 Feature coefficient analysis

Top coefficients ([`results/coefficients.csv`](results/coefficients.csv), [`results/coefficients.png`](results/coefficients.png)). Positive pushes towards attack, negative towards normal.

| Feature | Coef | Interpretation |
|---|---:|---|
| `proto_tcp` | −50.4 | TCP connections lean normal (most attack rows use other or unusual protocols) |
| `state_RST` | +40.2 | Connections ending in a reset are strongly attack-like (scans, failed exploits) |
| `dttl` | +26.0 | Destination TTL. A known strong UNSW-NB15 signal tied to the testbed's attack hosts |
| `dload` | −17.7 | High destination throughput looks like real two-way traffic, so normal |
| `dpkts` | +15.7 | Many destination packets, given the other features (partly offsets `dload`) |
| `proto_igmp`, `proto_arp`, `proto_udp` | −13.4, −9.7, −7.1 | These protocols lean normal |
| `state_CON`, `state_FIN`, `state_REQ` | −9.8, −5.2, −6.2 | Properly completed or ongoing connections lean normal |
| `service_dns` | +6.1 | DNS traffic leans attack (the Generic category is mostly DNS-based) |

**Caveat:** with C=100 the model is barely regularised. Because every category of a one-hot group is kept, the individual one-hot coefficients are **not uniquely determined**: they can trade off against the intercept and each other. The *signs and rankings* are meaningful, but the exact magnitudes should not be over-interpreted. Permutation importance below is the more reliable measure.

### 7.3 Permutation importance

Drop in test PR-AUC when one raw feature is shuffled (20k-row test sample, 5 repeats) ([`results/permutation_importance.csv`](results/permutation_importance.csv), [`results/permutation_importance.png`](results/permutation_importance.png)):

| Rank | Feature | PR-AUC drop |
|---:|---|---:|
| 1 | `proto` | 0.312 |
| 2 | `state` | 0.149 |
| 3 | `dttl` | 0.141 |
| 4 | `service` | 0.115 |
| 5 | `dpkts` | 0.073 |
| 6 | `dmean` | 0.047 |
| 7 | `dwin` | 0.041 |
| 8 | `ct_src_dport_ltm` | 0.034 |
| 9 | `swin` | 0.032 |
| 10 | `dload` | 0.032 |

**Takeaway:** this agrees with the coefficients. The model relies mostly on **what kind of connection it is** (protocol, state, service) and on **destination-side behaviour** (`dttl`, `dpkts`, `dmean`, `dwin`). The heavy dependence on `dttl` is worth flagging. It is known to be partly a testbed artefact of UNSW-NB15 and may not carry over to real networks.

### 7.4 Per-category recall, and class weighting by category

Share of each test category flagged as attack. For **Normal** this is the false-positive rate. ([`results/per_category_recall.csv`](results/per_category_recall.csv), [`results/per_category_recall.png`](results/per_category_recall.png))

| Category | n (test) | Default | Balanced | Δ (balanced − default) |
|---|---:|---:|---:|---:|
| Worms | 44 | 0.955 | 0.932 | −0.023 |
| Shellcode | 378 | 0.984 | 0.947 | −0.037 |
| Backdoor | 583 | 0.990 | 0.988 | −0.002 |
| Analysis | 677 | 0.914 | 0.914 | 0.000 |
| Reconnaissance | 3,496 | 0.996 | 0.974 | −0.023 |
| DoS | 4,089 | 0.981 | 0.964 | −0.017 |
| **Fuzzers** | 6,062 | **0.917** | **0.693** | **−0.224** |
| Exploits | 11,132 | 0.964 | 0.925 | −0.039 |
| Generic | 18,871 | 0.999 | 0.997 | −0.002 |
| *Normal (FPR)* | 37,000 | 0.384 | **0.273** | −0.111 |

**Takeaways:**
- **Rare categories are detected well.** Worms is at 93–95% and Shellcode at 95–98%. The worry from EDA (that the rare classes would be swamped by Generic and Exploits) did not materialise for LR. Note that Worms has only 44 rows, so its recall carries about ±7 pp of sampling uncertainty.
- **Balanced weighting costs a little recall in every category** (because attacks are the majority, as explained in §5.3). In return it cuts false alarms on normal traffic by 11 points.
- **Fuzzers pay almost all of that price** (−22 pp). Fuzzers send malformed but otherwise normal-looking traffic, so they sit closest to the decision boundary. Lowering the attack weight pushes many of them over to "normal".
- **Choosing a weighting is a security decision.** If missing Fuzzers is unacceptable, use default weighting (or balanced with a lower threshold) and accept more false alarms.

---

## 8. Discussion

**Why validation looks much better than test (FPR 10% → 27%, F1 0.95 → 0.86):**
1. **Prior shift.** Attack share drops from 68% (train) to 55% (test). With fewer attacks, the same error rate costs more precision.
2. **Distribution shift in normal traffic.** UNSW-NB15's official train and test files were not drawn from the same pool, and the test file's normal traffic is harder. ROC-AUC still holds up well (0.985 → 0.957), so the model *ranks* reasonably well, but the 0.5 threshold learned on training data is too aggressive for the test distribution.
3. **Duplicates.** 42% of training rows are duplicates, so a random validation split shares many rows with training. That makes validation optimistic.

**What LR does well:** it is fast, transparent, catches 93% of attacks including the rare ones, and its PR-AUC of 0.97 means a better threshold choice can trade false alarms for recall very effectively.

**Where LR is limited:** it can only draw a straight decision boundary in feature space. Fuzzers and part of the normal traffic overlap in ways a linear model cannot separate. Tree-based models from the rest of the team should do better on exactly these rows.

## 9. Limitations

- Threshold fixed at 0.5. No validation-tuned operating point at an agreed FPR budget.
- Duplicates were not removed, so validation scores are optimistic.
- Permutation importance used a 20k-row sample of the test set to save time.
- One-hot coefficients are not uniquely determined under weak regularisation (see §7.2).
- Worms (n=44) and Shellcode (n=378) recall have wide confidence intervals.
- `dttl`/`sttl` are suspected testbed artefacts. Generalisation to other networks is not tested.

## 10. Integration notes (for the team)

```python
import joblib, pandas as pd, sys
sys.path.insert(0, "model/Logistic_Reg/src")
import preprocessing as pp

pre = joblib.load("model/Logistic_Reg/saved_model/preprocessor.joblib")
clf = joblib.load("model/Logistic_Reg/saved_model/logistic_regression.joblib")

df  = pd.read_csv("model/Logistic_Reg/data/UNSW_NB15_testing-set.csv")
prob_attack = clf.predict_proba(pp.transform(pre, df[pp.ALL_FEATURES]))[:, 1]
```

- Same 42 raw features, the same exclusions (`id`, `label`, `attack_cat`), and the same 80/20 seed-42 split as agreed in Section 4.
- All test metrics are in `results/metrics.json` for the comparison table.
