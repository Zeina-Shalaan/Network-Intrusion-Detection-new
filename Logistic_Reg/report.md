# Logistic Regression for Network Intrusion Detection (UNSW-NB15)

**Goal:** a binary classifier that separates normal network traffic (label 0) from attack traffic (label 1), built with Logistic Regression (LR) and evaluated on the official UNSW-NB15 test set.

This report covers the research, EDA, preprocessing, experiments, final model, test results, and what we learned from them.

## Research questions

| RQ | Question | Where it is answered |
|---|---|---|
| RQ | Question | Where it is answered |
|---|---|---|
| RQ1: Model performance | Which model balances precision and attack recall? | §6, §7.1, §8 |
| RQ2: Feature relevance | Which traffic features contribute most to detection? | §7.2, §7.3 |
| RQ3: Rare attacks | How does class imbalance affect rare attack detection? | §5.3, §7.4 |

The comparison across models belongs to the team report. This report gives LR's side of each question.

**Short answers for LR:**

- **RQ1.** LR leans towards recall. At its validation-tuned threshold (0.3) it reaches 97.8% attack recall on test but only 75.6% precision, flagging 38.6% of normal traffic. The 0.5 threshold gives a more even split (precision 80.7%, recall 93.2%, F1 0.865). On test, the best balance would be around 0.7 (precision 92.4%, recall 84.7%, F1 0.884), but that was seen on test data and cannot be used to choose. The ranking quality is good (PR-AUC 0.968), so the balance depends mainly on where the threshold is set.
- **RQ2.** The type of connection contributes most: `proto`, `state` and `service` are three of the top four features by permutation importance. Destination-side behaviour comes next (`dttl`, `dpkts`, `dmean`, `dwin`). The heavy reliance on `dttl` is likely partly a testbed artefact of UNSW-NB15.
- **RQ3.** Two kinds of imbalance are at play. Across categories, rare attacks are still detected well: Worms (44 test rows) at 95 to 98% recall, Shellcode at 98 to 99%, Backdoor at 99%, Analysis at 91%. Category size does not predict difficulty, since Fuzzers (6,062 rows) is the hardest at 92 to 93%. In the binary split, attacks are the majority (68%), so `balanced` weighting down-weights them. At a shared 0.5 threshold that cost Fuzzers 22 points of recall, but with each model at its own tuned threshold the two weightings differ by 2.3 points or less in every category. On this data, correcting the imbalance mostly acts as a threshold shift.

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
│   ├── train.py                        # 24-model experiment grid, threshold tuning, final model
│   └── evaluate.py                     # all test-set metrics, plots, analyses
├── saved_model/
│   ├── preprocessor.joblib             # fitted ColumnTransformer
│   ├── logistic_regression.joblib      # final model
│   ├── logistic_regression_alt_weight.joblib  # same model, other class weighting
│   └── selected_config.json            # chosen hyperparameters, thresholds, validation scores
└── results/                            # every table and figure referenced below
```

**How to reproduce:**

```bash
cd src
python train.py      # ~20 min (liblinear L1 fits at large C are the slow part)
python evaluate.py   # ~1 min
```

Dependencies: `pip install -r requirements.txt`. Seed = 42 everywhere.

**Notebook version:** `notebooks/02_logistic_regression_training.ipynb` runs the same steps in one place, with the same layout as the team's Random Forest notebook. It retrains the chosen configuration on the full training set (all 175,341 rows) and saves one pipeline holding both the preprocessing and the model: `saved_model/logistic_regression_final.joblib`. Its output files start with `lr_` in `results/`. The notebook keeps the 0.5 threshold, so compare it with the 0.5 row of §7.1. There the scores are almost identical to `evaluate.py`: accuracy 0.839 vs 0.840, PR-AUC 0.968 for both, false-positive rate 0.276 vs 0.273.

## 2. Algorithm research (summary)

LR models the log-odds of "attack" as a weighted sum of the features and passes it through a sigmoid to get a probability. We chose it as a baseline for three reasons. Each coefficient shows how much a feature pushes towards "attack" or "normal", so the model is easy to read. It trains in seconds and gives the team's other models a reference point. It needs scaled inputs, because regularisation penalises all coefficients equally, which is why we standardise.

The settings we tuned:

| Hyperparameter | Meaning |
|---|---|
| `C` | Inverse regularisation strength. Small C = strong penalty and a simpler model; large C = weak penalty. |
| `penalty` | L2 shrinks all weights smoothly. L1 can push weights to exactly 0, which acts as feature selection. |
| `class_weight` | `default` weighs every row equally. `balanced` re-weights the classes so each one contributes equally to the loss. |
| decision threshold | The probability above which a row is called an attack. Tuned on validation after the model is chosen (§5.5). |

Solver: `liblinear`, which supports both L1 and L2 for binary problems.

## 3. EDA findings (from `notebooks/eda.ipynb`)

| Check | Finding | Decision |
|---|---|---|
| Class balance | Train is 68.1% attack, test is 55.1% attack | Prior shift: precision on validation will look better than on test (see §8) |
| Missing values / ±inf | None in train or test | No imputation needed |
| `id` column | Strictly increasing, and label jumps from 0 → 1 across id deciles | Dropped: it reflects row order (leakage), not traffic |
| `attack_cat` | Category labels (Generic, Exploits, Worms, …) | Not a feature. Kept aside, row-aligned, for the per-category analysis only |
| Duplicates | 42.4% of training feature vectors are duplicates | Kept (documented as a limitation; the official test set must stay unchanged) |
| Rare categories | Worms = 44 test rows, Shellcode = 378 | Watch recall on these specifically |

**Feature set (42 raw features):** 39 numeric traffic statistics (duration, bytes, packets, TTLs, loads, jitter, TCP timings, connection counters, …) plus 3 categorical features (`proto`, `service`, `state`).

## 4. Preprocessing (`src/preprocessing.py`)

- **Numeric (39):** `StandardScaler`, so each feature has mean 0 and std 1.
- **Categorical (3):** `OneHotEncoder(handle_unknown="ignore")`. A protocol or state that appears only in the test set becomes an all-zero row instead of raising an error.
- **Result:** 192 features after encoding.
- **No leakage:** the preprocessor is fit only on the 80% training split and only applied to validation and test data. The EDA notebook has a self-test for this: the scaler means change when validation rows are added, so validation was not used in fitting.
- **Validation split:** 80/20, stratified on the label, seed 42. That gives 140,272 training rows and 35,069 validation rows.

## 5. Hyperparameter experiments (`src/train.py`)

### 5.0 Initial baseline

Before tuning, we trained a plain baseline with scikit-learn's defaults (C=1, L2, no class weighting) on the 80% training split and scored it on the validation split.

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

The baseline already ranks traffic well (PR-AUC 0.992), but it flags 17% of normal traffic as an attack. Tuning C and the penalty barely changes PR-AUC (5.1 and 5.2). Balanced weighting cuts the false-positive rate to about 10% at the 0.5 threshold (5.3). Fuzzers is the hardest category even for the baseline, with recall 0.951.

We ran a full grid of 6 values of C × 2 penalties × 2 class weightings = 24 models, each scored on the validation split and never on the test set.

**Selection metric: validation PR-AUC.** It does not depend on a threshold, and it measures how well the model ranks attacks above normal traffic.

Full log: [`results/hyperparameter_comparison.csv`](results/hyperparameter_comparison.csv)

### 5.1 Effect of C (L2, balanced, threshold 0.5)

| C | PR-AUC | ROC-AUC | F1 | Precision | Recall | FPR |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 0.9863 | 0.9737 | 0.9486 | 0.9248 | 0.9736 | 0.169 |
| 0.01 | 0.9909 | 0.9818 | 0.9494 | 0.9406 | 0.9585 | 0.129 |
| 0.1 | 0.9916 | 0.9838 | 0.9501 | 0.9473 | 0.9529 | 0.113 |
| 1 | 0.9919 | 0.9845 | 0.9506 | 0.9502 | 0.9509 | 0.106 |
| 10 | 0.9920 | 0.9848 | 0.9504 | 0.9512 | 0.9496 | 0.104 |
| **100** | **0.9925** | **0.9850** | **0.9507** | **0.9518** | **0.9496** | **0.103** |

Very strong regularisation (C=0.001) clearly hurts. From C=0.1 upwards the scores differ only in the third decimal. The model does not overfit even with weak regularisation, since 140k rows is plenty of data for a linear model with 192 features.

### 5.2 L1 vs L2 (validation PR-AUC; non-zero coefficients for L1)

| C | L1 PR-AUC | L1 non-zero coefs | L2 PR-AUC |
|---:|---:|---:|---:|
| 0.001 | 0.9863 | 20 / 192 | 0.9863 |
| 0.01 | 0.9907 | 34 | 0.9909 |
| 0.1 | 0.9918 | 46 | 0.9916 |
| 1 | 0.9920 | 63 | 0.9919 |
| 10 | 0.9920 | 69 | 0.9920 |
| 100 | 0.9924 | 188 | 0.9925 |

(balanced weighting shown; default weighting follows the same pattern)

L1 and L2 score practically the same, but L1 at C=1 uses only 63 of 192 features with no loss in PR-AUC, and at C=0.001 it keeps just 20. If a smaller model that is easier to explain is wanted, L1 at C=1 is a good choice. It costs training time: L1 with liblinear took 2 to 3.5 minutes per fit, against under 30 seconds for L2.

### 5.3 Default vs balanced class weighting (L2, C=100, validation, threshold 0.5) (RQ3)

| class_weight | PR-AUC | Precision | Recall | FPR |
|---|---:|---:|---:|---:|
| default | 0.9922 | 0.9266 | **0.9876** | 0.167 |
| balanced | **0.9925** | **0.9518** | 0.9496 | **0.103** |

In UNSW-NB15 the attack class is the majority (68%), so `balanced` down-weights attacks and up-weights normal traffic, the opposite of the usual "help the rare class" case. At a 0.5 threshold, balanced weighting gives fewer false alarms (FPR 16.7% → 10.3%) and slightly lower attack recall. PR-AUC barely changes, because class weighting mostly moves the decision threshold. §5.5 and §7.4 confirm this.

### 5.4 Selected configuration

**`C=100, penalty=L2, class_weight=balanced`** (see `saved_model/selected_config.json`)

1. It has the highest validation PR-AUC (0.9925). The margin over the runners-up is tiny, so in practice any C ≥ 1 is equivalent.
2. L2 trains roughly 5× faster than L1 at the same score.
3. Balanced weighting gave the lowest false-alarm rate on validation at the 0.5 threshold.

### 5.5 Threshold tuning (validation)

After choosing the model, `train.py` tries thresholds from 0.1 to 0.9 on the validation split and keeps the one with the highest F1. It does this separately for the final model and its default-weighted twin, so the comparison in §7.4 uses each model at its own best threshold. The test set is not used. Full table: [`results/threshold_tuning_validation.csv`](results/threshold_tuning_validation.csv)

| Threshold | F1 | Precision | Recall | FPR |
|---:|---:|---:|---:|---:|
| 0.1 | 0.9553 | 0.9169 | 0.9971 | 0.193 |
| 0.2 | 0.9553 | 0.9198 | 0.9937 | 0.185 |
| **0.3** | **0.9560** | 0.9257 | 0.9883 | 0.169 |
| 0.4 | 0.9554 | 0.9363 | 0.9753 | 0.142 |
| 0.5 | 0.9507 | 0.9518 | 0.9496 | 0.103 |
| 0.6 | 0.9397 | 0.9694 | 0.9118 | 0.061 |
| 0.7 | 0.9158 | 0.9841 | 0.8564 | 0.030 |
| 0.8 | 0.8747 | 0.9939 | 0.7810 | 0.010 |
| 0.9 | 0.8316 | 0.9972 | 0.7132 | 0.004 |

(final model, balanced weighting)

**Chosen thresholds:** 0.3 for the balanced model and 0.5 for the default-weighted twin.

Between 0.1 and 0.5, F1 stays between 0.951 and 0.956 while FPR nearly doubles, from 10% to 19%. F1 is computed on the attack class, and attacks are 68% of the validation rows, so false alarms on the smaller normal class hardly lower it. Maximising F1 therefore picks a low threshold that trades false alarms for recall. On validation that costs 6.6 extra points of FPR for 0.005 of F1. §6 shows what it costs on the test set.

## 6. Final results on the official test set (`src/evaluate.py`) (RQ1)

| Metric | Final model (balanced, threshold 0.3) | Same model at 0.5 | Default weighting (threshold 0.5) |
|---|---:|---:|---:|
| Accuracy | 0.8144 | **0.8397** | 0.8142 |
| Precision | 0.7563 | **0.8068** | 0.7569 |
| Recall | **0.9781** | 0.9320 | 0.9761 |
| F1 | 0.8530 | **0.8649** | 0.8526 |
| FPR (normal traffic flagged) | 0.3861 | **0.2734** | 0.3842 |
| ROC-AUC | 0.9568 | 0.9568 | 0.9566 |
| PR-AUC | 0.9677 | 0.9677 | 0.9670 |

ROC-AUC and PR-AUC do not depend on the threshold, so they are the same in the first two columns.

**Confusion matrix (final model, threshold 0.3):**

|  | Predicted Normal | Predicted Attack |
|---|---:|---:|
| **Actual Normal** (37,000) | 22,713 (TN) | 14,287 (FP) |
| **Actual Attack** (45,332) | 995 (FN) | 44,337 (TP) |

Classification report: [`results/classification_report.txt`](results/classification_report.txt)

Figures:
- Confusion matrix: [`results/confusion_matrix.png`](results/confusion_matrix.png)
- ROC curve: [`results/roc_curve.png`](results/roc_curve.png)
- Precision-Recall curve: [`results/pr_curve.png`](results/pr_curve.png)

At the tuned threshold the model catches 97.8% of attacks and misses only 995. In exchange, 38.6% of normal test traffic gets flagged (14,287 false alarms). Compared with the 0.5 threshold, it catches 2,088 more attacks and raises 4,171 more false alarms, and test F1 drops from 0.865 to 0.853. The threshold that was best on validation is worse on test. Section 8 explains why.

## 7. Security analyses

### 7.1 Precision-Recall curve and the trade-off (RQ1)

PR-AUC is 0.968, against a chance level of 0.55 (the attack rate in the test set). The table shows what each threshold gives on the test set ([`results/threshold_tradeoff.csv`](results/threshold_tradeoff.csv)):

| Threshold | Precision | Recall | F1 | FPR | False alarms | Missed attacks |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.749 | 0.997 | 0.855 | 0.410 | 15,174 | 157 |
| 0.2 | 0.751 | 0.989 | 0.854 | 0.402 | 14,878 | 512 |
| **0.3 (chosen)** | **0.756** | **0.978** | **0.853** | **0.386** | **14,287** | **995** |
| 0.4 | 0.771 | 0.961 | 0.856 | 0.349 | 12,916 | 1,786 |
| 0.5 | 0.807 | 0.932 | 0.865 | 0.273 | 10,116 | 3,083 |
| 0.6 | 0.863 | 0.895 | 0.879 | 0.174 | 6,430 | 4,779 |
| 0.7 | 0.924 | 0.847 | 0.884 | 0.085 | 3,160 | 6,925 |
| 0.8 | 0.977 | 0.780 | 0.867 | 0.023 | 844 | 9,989 |
| 0.9 | 0.993 | 0.722 | 0.836 | 0.006 | 231 | 12,583 |

How to read the trade-off:
- A low threshold (0.1 to 0.3) lets almost no attack through, but analysts get around 14 to 15k false alarms. This suits a first-stage filter whose alerts go on to a second system.
- A high threshold (0.8 to 0.9) makes alerts almost always real (precision above 97%), but 22 to 28% of attacks are missed. This suits automatic blocking, where a false positive cuts off legitimate users.
- Between 0.5 and 0.7, FPR drops from 27% to 8.5% while recall only falls from 93% to 85%. That is the steepest part of the curve.

On test, F1 peaks at 0.7 (0.884), while on validation it peaked at 0.3. We cannot switch to 0.7 based on this table: choosing a threshold from test results would make the test scores optimistic. The table is for discussion only. The deployed threshold should come from validation data.

### 7.2 Feature coefficient analysis (RQ2)

Top coefficients ([`results/coefficients.csv`](results/coefficients.csv), [`results/coefficients.png`](results/coefficients.png)). Positive pushes towards attack, negative towards normal. Coefficients do not depend on the threshold.

| Feature | Coef | Interpretation |
|---|---:|---|
| `proto_tcp` | −50.4 | TCP connections lean normal (most attack rows use other or unusual protocols) |
| `state_RST` | +40.2 | Connections ending in a reset look strongly like attacks (scans, failed exploits) |
| `dttl` | +26.0 | Destination TTL. A strong UNSW-NB15 signal tied to the testbed's attack hosts |
| `dload` | −17.7 | High destination throughput looks like real two-way traffic, so normal |
| `dpkts` | +15.7 | Many destination packets, given the other features (partly offsets `dload`) |
| `proto_igmp`, `proto_arp`, `proto_udp` | −13.4, −9.7, −7.1 | These protocols lean normal |
| `state_CON`, `state_FIN`, `state_REQ` | −9.8, −5.2, −6.2 | Completed or ongoing connections lean normal |
| `service_dns` | +6.1 | DNS traffic leans attack (the Generic category is mostly DNS-based) |

**Caveat:** with C=100 the model is barely regularised. Every category of a one-hot group is kept, so the individual one-hot coefficients are not uniquely determined: they can trade off against the intercept and each other. Their signs and rankings mean something, but their exact sizes do not. Permutation importance (below) is more reliable.

### 7.3 Permutation importance (RQ2)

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

This agrees with the coefficients. The model relies mostly on the type of connection (protocol, state, service) and on destination-side behaviour (`dttl`, `dpkts`, `dmean`, `dwin`). Its heavy use of `dttl` is a concern, because that feature is known to be partly a testbed artefact of UNSW-NB15 and may not carry over to real networks.

### 7.4 Per-category recall, and class weighting by category (RQ3)

Share of each test category flagged as attack, with each model at its own tuned threshold (balanced at 0.3, default at 0.5). For Normal this is the false-positive rate. ([`results/per_category_recall.csv`](results/per_category_recall.csv), [`results/per_category_recall.png`](results/per_category_recall.png))

| Category | n (test) | Default (0.5) | Balanced (0.3) | Δ (balanced − default) |
|---|---:|---:|---:|---:|
| Worms | 44 | 0.955 | 0.977 | +0.023 |
| Shellcode | 378 | 0.984 | 0.989 | +0.005 |
| Backdoor | 583 | 0.990 | 0.990 | 0.000 |
| Analysis | 677 | 0.914 | 0.914 | 0.000 |
| Reconnaissance | 3,496 | 0.996 | 0.997 | +0.000 |
| DoS | 4,089 | 0.981 | 0.981 | +0.001 |
| Fuzzers | 6,062 | 0.917 | 0.927 | +0.010 |
| Exploits | 11,132 | 0.964 | 0.966 | +0.002 |
| Generic | 18,871 | 0.999 | 0.999 | 0.000 |
| *Normal (FPR)* | 37,000 | 0.384 | 0.386 | +0.002 |

What this shows:
- **Rare categories are detected well.** Worms is at 95 to 98% and Shellcode at 98 to 99%. The EDA concern that Generic and Exploits would swamp the rare classes did not hold for LR. Worms has only 44 rows, so its recall carries about ±7 pp of sampling uncertainty.
- **With tuned thresholds, the two weightings behave almost the same.** Every category moves by 2.3 points or less, and the false-alarm rate by 0.2 points. When both models used 0.5 (previous run), balanced weighting cut Fuzzers recall by 22 points and false alarms by 11. Nearly all of that difference came from the threshold. Class weighting on this data mostly moves the decision boundary.
- **Fuzzers remain the hardest real category** (92 to 93%). Fuzzers send malformed but otherwise normal-looking traffic, so they sit closest to the decision boundary.
- The operating point is a security decision. A threshold that protects Fuzzers recall also raises false alarms on normal traffic, whichever weighting is used.

## 8. Discussion (RQ1)

**Why validation looks much better than test (FPR 17% → 39%, F1 0.956 → 0.853 at threshold 0.3):**
1. **Prior shift.** The attack share drops from 68% (train) to 55% (test). With fewer attacks, the same error rate costs more precision.
2. **Distribution shift in normal traffic.** UNSW-NB15's official train and test files were not drawn from the same pool, and the test file's normal traffic is harder. ROC-AUC holds up (0.985 → 0.957), so the model still ranks reasonably well, but any threshold picked on training-file data is too aggressive for the test distribution.
3. **Duplicates.** 42% of training rows are duplicates, so a random validation split shares many rows with training, which makes validation optimistic.

**Why threshold tuning made the test result worse.** The F1 search moved the threshold from 0.5 down to 0.3. On validation, where attacks are 68% of rows, the extra false alarms barely registered in F1. On test, where normal traffic is 45% of rows and harder to classify, the same move added 4,171 false alarms and lowered F1 from 0.865 to 0.853. The test table (§7.1) suggests a threshold around 0.6 to 0.7 would have been better, but that conclusion comes from test data and cannot be used to choose. A threshold chosen by a false-alarm limit (for example, the highest recall with validation FPR ≤ 5%, which gives 0.7 here) would point the same way without touching the test set.

**What LR does well:** it is fast and transparent, it catches 98% of attacks including the rare ones at the tuned threshold, and its PR-AUC of 0.97 means the threshold can trade false alarms for recall over a wide range.

**Where LR is limited:** it can only draw a straight decision boundary in feature space. Fuzzers and part of the normal traffic overlap in ways a linear model cannot separate. The team's tree-based models should do better on these rows.

## 9. Limitations

- The threshold was chosen by maximum validation F1. Because attacks are the majority class, this favours recall and raised the test false-alarm rate to 39%. Choosing it at an agreed FPR budget would suit an IDS better.
- Duplicates were not removed, so validation scores are optimistic.
- Permutation importance used a 20k-row sample of the test set to save time.
- One-hot coefficients are not uniquely determined under weak regularisation (see §7.2).
- Worms (n=44) and Shellcode (n=378) recall have wide confidence intervals.
- `dttl`/`sttl` are suspected testbed artefacts, and generalisation to other networks is not tested.

## 10. Integration notes (for the team)

```python
import json, joblib, pandas as pd, sys
sys.path.insert(0, "model/Logistic_Reg/src")
import preprocessing as pp

pre = joblib.load("model/Logistic_Reg/saved_model/preprocessor.joblib")
clf = joblib.load("model/Logistic_Reg/saved_model/logistic_regression.joblib")
cfg = json.load(open("model/Logistic_Reg/saved_model/selected_config.json"))

df  = pd.read_csv("model/Logistic_Reg/data/UNSW_NB15_testing-set.csv")
prob_attack = clf.predict_proba(pp.transform(pre, df[pp.ALL_FEATURES]))[:, 1]
pred = (prob_attack >= cfg["final"]["threshold"]).astype(int)  # 0.3, tuned on validation
```

- Same 42 raw features, the same exclusions (`id`, `label`, `attack_cat`), and the same 80/20 seed-42 split as agreed in Section 4.
- All test metrics, including the threshold used, are in `results/metrics.json` for the comparison table.
