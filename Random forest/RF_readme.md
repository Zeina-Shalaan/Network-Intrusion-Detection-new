# Random Forest Classifier — Network Intrusion Detection (UNSW-NB15)

---

## 1. Folder Structure & How to Run

```text
Random forest/
├── Report/
│   ├── figures/                       # Publication plots (category distribution, importance, recall, threshold)
│   └── make_figures.py                # Rebuilds Report/figures/ from saved results/
├── results/                           # Official test metrics, predictions, experiments, RQ2/RQ3 CSVs & plots
├── saved_model/                       # Local trained pipeline location (gitignored)
├── src/
│   ├── eda.py                         # Exploratory data analysis & processed feature-name export
│   ├── preprocessing.py               # Feature/target separation & unscaled OneHotEncoder ColumnTransformer
│   ├── train.py                       # Trains final selected pipeline on 100% of official training set
│   ├── evaluate.py                    # Evaluates saved pipeline on official test set & writes results/
│   └── random_forest_experiments.py   # Full hyperparameter, class-weight, category-weight & threshold experiments
└── RF_readme.md
```

Run from the repository root using the root virtual environment (`.venv`, Python `3.11.9`, dependencies in `../requirements.txt`, `RANDOM_STATE = 42`):

```powershell
.\.venv\Scripts\python.exe "Random forest\src\eda.py"
.\.venv\Scripts\python.exe "Random forest\src\train.py"
.\.venv\Scripts\python.exe "Random forest\src\evaluate.py"
# Optional full experiment suite & report figures:
.\.venv\Scripts\python.exe "Random forest\src\random_forest_experiments.py"
.\.venv\Scripts\python.exe "Random forest\Report\make_figures.py"
```

---

## 2. Dataset, EDA & Preprocessing

- **Splits:** Official train = `175,341 × 45` (`56,000` Normal = `31.94%`, `119,341` Attack = `68.06%`); Official test = `82,332 × 45` (`37,000` Normal = `44.94%`, `45,332` Attack = `55.06%`).
- **Columns:** Excluded `id` (sequential row identifier), `attack_cat` (retained separately for post-prediction RQ3 analysis), and `label` (target). Used all **42 predictive features** (`39` numerical + `3` categorical: `proto`, `service`, `state`).
- **Hygiene:** `0` missing values, `0` infinite values, and `0` exact full-row duplicates. Nine attack categories are heavily imbalanced, ranging from `Generic` (`40,000` train) down to `Worms` (`130` train).
- **Preprocessing (`src/preprocessing.py`):** Wrapped inside a scikit-learn `Pipeline` using `OneHotEncoder(handle_unknown="ignore")` on `proto`, `service`, `state` + `"passthrough"` (unscaled) on all `39` numerical features → **`192` encoded features**. Fitted strictly on training data.
- **Validation Split:** Stratified 80/20 split on `label` (`140,272` train / `35,069` val, `random_state=42`). The official test set remained untouched until final evaluation.

---

## 3. Hyperparameter, Weighting & Threshold Experiments (Validation Set)

Logged in [results/random_forest_experiments.csv](results/random_forest_experiments.csv), [results/n_estimators_comparison.csv](results/n_estimators_comparison.csv), and [results/threshold_tuning_validation.csv](results/threshold_tuning_validation.csv):

- **Baseline (`n_estimators=100`, `max_depth=None`, `min_samples_leaf=1`, `max_features="sqrt"`):** Validation F1 `0.9706`, FPR `0.0767`, train time `93.94 s`.
- **`n_estimators` (`100 / 200 / 300`):** `200` trees achieved the highest validation F1 (`0.9709` in `185.0 s`) vs. `100` (`0.9706`, `88.5 s`) and `300` (`0.9707`, `270.5 s`).
- **`max_depth` (`None / 10 / 20 / 30`) & `min_samples_leaf` (`1 / 2 / 4 / 8`):** Unrestricted depth (`None`, F1 `0.9709`) and `min_samples_leaf=1` (`0.9709`) outperformed shallower trees (`depth=10`: `0.9573`; `leaf=8`: `0.9671`).
- **`max_features` (`sqrt / log2 / None`):** `None` (all features) slightly improved F1 (`0.9717`) but took `867.9 s` (~4.7× slower); `sqrt` (`0.9709`, `183.6 s`) was chosen for efficiency.
- **Class & Category Weighting:**
  - `class_weight="balanced"` slightly lowered validation F1 (`0.9706 → 0.9701`) and raised FPR (`7.67% → 7.82%`).
  - Optional inverse-frequency `attack_cat` sample weighting ([results/category_weighting_comparison.csv](results/category_weighting_comparison.csv)) lowered validation F1 (`0.9698`) and raised FPR (`7.97%`), improving `Analysis` slightly while reducing `Fuzzers` and `Shellcode`.
- **Decision Threshold Tuning (`0.05` to `0.95`, step `0.05`, validation only):** Peak validation F1 (`0.9709`, Precision `96.42%`, Recall `97.76%`, FPR `7.73%`) occurred at **`0.50`**, confirming the default threshold.

**Final Selected Configuration:**  
`RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=1, max_features="sqrt", class_weight=None, random_state=42, n_jobs=-1)`, `threshold=0.5`.

---

## 4. Official Test Results (RQ1)

Retrained once on 100% of the official training set (`175,341` rows) and evaluated on the untouched official test set (`82,332` rows) ([results/final_test_metrics.csv](results/final_test_metrics.csv), [results/final_test_predictions.csv](results/final_test_predictions.csv)):

| Split Evaluated | Accuracy | Precision | Attack Recall | F1-Score | FPR | ROC-AUC | PR-AUC | Train Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (`35,069`, 80% train) | `0.9601` | `0.9642` | `0.9776` | `0.9709` | `0.0773` | `0.9938` | `0.9969` | `181.83 s` |
| **Official Test (`82,332`, 100% train)** | **`0.8709`** | **`0.8171`** | **`0.9863`** | **`0.8938`** | **`0.2705`** | **`0.9790`** | **`0.9826`** | **`349.66 s`** *(327.86 s in threshold run)* |

- **Official Test Confusion Matrix (`results/final_test_confusion_matrix.png`):** `TN = 26,991`, `FP = 10,009`, `FN = 619`, `TP = 44,713`.
- **Key Takeaway:** Very strong attack coverage (`98.63%` recall; only `619` missed attacks) and top ranking quality (`ROC-AUC 0.9790`, `PR-AUC 0.9826`), with a noticeable generalization gap in false alarms (`7.73%` val FPR → `27.05%` test FPR) driven by normal-traffic shift between the official UNSW-NB15 splits.

---

## 5. Feature Relevance (RQ2)

Evaluated using built-in Random Forest Gini importance (`192` encoded features) and validation Attack-F1 permutation importance (`n_repeats=5`, **42 original unencoded features**):

| Rank | Built-in Gini (`random_forest_feature_importance.csv`) | Importance | Permutation (`random_forest_permutation_importance.csv`) | Val F1 Drop (± std) |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `ct_state_ttl` | `0.0997` | `ct_srv_dst` | `0.004278 ± 0.000141` |
| 2 | `dload` | `0.0835` | `service` | `0.004004 ± 0.000300` |
| 3 | `sttl` | `0.0813` | `ct_dst_src_ltm` | `0.003143 ± 0.000143` |
| 4 | `sload` | `0.0407` | `ct_srv_src` | `0.002815 ± 0.000253` |
| 5 | `dttl` | `0.0378` | `sbytes` | `0.002745 ± 0.000344` |
| 6 | `ct_srv_dst` | `0.0367` | `dmean` | `0.002364 ± 0.000304` |
| 7 | `dmean` | `0.0359` | `smean` | `0.002050 ± 0.000297` |
| 8 | `sbytes` | `0.0359` | `synack` | `0.001688 ± 0.000188` |
| 9 | `ackdat` | `0.0334` | `dttl` | `0.001387 ± 0.000194` |
| 10 | `rate` | `0.0300` | `ct_dst_ltm` | `0.001379 ± 0.000212` |

`ct_srv_dst`, `sbytes`, `dmean`, and `dttl` appear in the Top 10 of both methods. Individual permutation drops are small in magnitude because the 200-tree ensemble compensates via correlated features when a single column is shuffled.

---

## 6. Rare Attack Detection (RQ3)

Evaluated post-prediction on [results/final_test_predictions.csv](results/final_test_predictions.csv) ([results/final_test_per_category_recall.csv](results/final_test_per_category_recall.csv), `Report/figures/per_category_recall.png`):

| Attack Category | Train | Test | Detected | Missed | Official Test Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Worms` *(rarest)* | `130` | `44` | `44` | `0` | `1.0000` |
| `Shellcode` | `1,133` | `378` | `376` | `2` | `0.9947` |
| `Backdoor` | `1,746` | `583` | `583` | `0` | `1.0000` |
| `Analysis` | `2,000` | `677` | `677` | `0` | `1.0000` |
| `Reconnaissance` | `10,491` | `3,496` | `3,495` | `1` | `0.9997` |
| `DoS` | `12,264` | `4,089` | `4,086` | `3` | `0.9993` |
| **`Fuzzers`** | `18,184` | `6,062` | **`5,491`** | **`571`** | **`0.9058`** |
| `Exploits` | `33,393` | `11,132` | `11,090` | `42` | `0.9962` |
| `Generic` | `40,000` | `18,871` | `18,871` | `0` | `1.0000` |

- **Key Finding:** All rare categories reached `99.47%–100%` recall (`Worms`, `Backdoor`, `Analysis`, and `Generic` at `100%`). **`Fuzzers`** (`90.58%` recall) accounted for `571` of the `619` (`92.2%`) missed test attacks. Neither `class_weight="balanced"`, category-based sample weighting, nor validation threshold tuning (`best = 0.50`) improved overall performance.

---

## 7. Limitations

- **High test false-alarm rate (`27.05%` vs. `7.73%` val):** Normal-traffic distribution shift between official UNSW-NB15 train and test splits causes `10,009` false alerts at the default `0.5` threshold.
- **Computational cost & interpretability:** Training 200 full-depth trees took `~350 s` (`~5.8 min`), produces a large model binary (gitignored), and cannot be traced as a single readable rule path.
- **Small rare-category sample size:** `Worms` has only `44` test records, so its `100%` recall should be interpreted cautiously.
