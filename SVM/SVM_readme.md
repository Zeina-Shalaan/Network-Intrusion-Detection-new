# Support Vector Machine (SVM) — Network Intrusion Detection (UNSW-NB15)

**Author:** Mennatallah Fouad (Person 3 — SVM Workstream)  
**Task:** Supervised Binary Classification (`0` = Normal, `1` = Attack; Attack = positive class)  
**Dataset:** Official UNSW-NB15 (`175,341` training / `82,332` official testing records, stored centrally in `../data/raw/`)

---

## 1. Folder Structure & How to Run

```text
SVM/
├── experiments/               # experiment_log.csv (full run table in results/metrics/svm_comparison.csv)
├── results/
│   ├── metrics/               # svm_comparison.csv, best_model_config.json, official_test_metrics.json, RQ2/RQ3 CSVs
│   ├── plots/                 # Confusion matrix, ROC, PR, and training wall-time / CPU / memory plots
│   ├── predictions/           # official_test_predictions.csv (82,332 rows)
│   └── split_summary.json
├── saved_model/               # Local svm_final_pipeline.joblib location (gitignored)
├── src/
│   ├── eda.py                               # Exploratory data analysis
│   ├── preprocessing.py                     # Stratified 80/20 split & leakage-free imputer/scaler/OHE pipeline
│   ├── train.py                             # Full-split LinearSVC grid + 5k-row RBF diagnostic + resource logging
│   ├── evaluate.py                          # Full-train refit & one-time official test evaluation
│   ├── analyze.py                           # Official test per-category attack recall (RQ3)
│   ├── permutation_importance.py            # Validation Attack-F1 permutation importance (RQ2)
│   ├── class_weight_category_comparison.py  # Validation-only None vs. balanced per-category recall
│   ├── plot_training_cost.py                # Wall-time, CPU-time, and peak RSS memory plots
│   └── resource_monitor.py                  # Wall-clock, CPU time, and sampled RSS memory tracker
└── SVM_readme.md
```

Run from the repository root using the root virtual environment (`.venv`, Python `3.11.9`, dependencies in `../requirements.txt`, `RANDOM_STATE = 42`):

```powershell
.\.venv\Scripts\python.exe SVM\src\eda.py
.\.venv\Scripts\python.exe SVM\src\preprocessing.py
.\.venv\Scripts\python.exe SVM\src\train.py
.\.venv\Scripts\python.exe SVM\src\plot_training_cost.py
.\.venv\Scripts\python.exe SVM\src\class_weight_category_comparison.py
.\.venv\Scripts\python.exe SVM\src\permutation_importance.py
.\.venv\Scripts\python.exe SVM\src\evaluate.py
.\.venv\Scripts\python.exe SVM\src\analyze.py
```

---

## 2. Dataset, EDA & Preprocessing

- **Splits:** Official train = `175,341 × 45` (`56,000` Normal = `31.94%`, `119,341` Attack = `68.06%`); Official test = `82,332 × 45` (`37,000` Normal = `44.94%`, `45,332` Attack = `55.06%`).
- **Columns:** Excluded `id`, `attack_cat` (retained separately for post-prediction RQ3 recall), and `label` (target). Used all **42 raw features** (`39` numerical + `3` categorical: `proto`, `service`, `state`).
- **Hygiene:** `0` missing values and `0` exact full-row duplicates in training; wide scale dispersion across numerical features requires standardization for margin-based SVM optimization.
- **Preprocessing (`src/preprocessing.py`):** Stratified 80/20 split on `label` (`140,272` train / `35,069` val, `random_state=42`). Inside a scikit-learn `Pipeline` (fitted strictly on training data):
  - Numerical: `SimpleImputer(strategy="median")` → `StandardScaler()`
  - Categorical: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
- **Score note:** `LinearSVC` exposes continuous margin scores via `decision_function` (not calibrated probabilities); `average_precision_score` summarizes precision–recall ranking quality across thresholds.

---

## 3. Kernel & Hyperparameter Experiments (Validation Set)

Logged with wall-clock time, CPU time, and sampled peak process RSS memory in [results/metrics/svm_comparison.csv](results/metrics/svm_comparison.csv):

- **Full-Split `LinearSVC` (`140,272` train / `35,069` val, `max_iter=20000`):**

| C | `class_weight` | Accuracy | Precision | Recall | Attack F1 | Wall Time | CPU Time | Peak RSS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0.01` | `None` | `0.9355` | `0.9187` | `0.9932` | `0.9545` | `7.64 s` | `6.05 s` | `441.1 MB` |
| `0.1` | `None` | `0.9361` | `0.9199` | `0.9925` | `0.9548` | `11.66 s` | `11.45 s` | `442.7 MB` |
| `1.0` | `None` | `0.9365` | `0.9205` | `0.9925` | `0.9551` | `10.77 s` | `10.78 s` | `424.2 MB` |
| **`10.0`** | **`None`** | **`0.9367`** | **`0.9206`** | **`0.9926`** | **`0.9552`** | **`30.97 s`** | **`30.81 s`** | **`433.7 MB`** |
| `0.01–10.0` | `balanced` | `0.9309–0.9326` | `0.9421–0.9468` | `0.9545–0.9573` | `0.9496–0.9507` | `6.94–30.96 s` | `6.95–30.78 s` | `362.1–441.4 MB` |

- **RBF Feasibility Diagnostic (`5,000` train / `5,000` val stratified subset, `class_weight="balanced"`, `C ∈ {0.1, 1, 10}`, `gamma ∈ {"scale", 0.01, 0.1}`):** Best subset Attack F1 was `0.9531` (`C=1, gamma=0.01`, `0.81 s`, `161 MB` RSS). Because RBF scaling is computationally prohibitive on `140k+` rows, subset results are diagnostic only and explicitly excluded from final selection.

**Final Selected Configuration (highest validation Attack F1 among full-split `LinearSVC`):**  
`LinearSVC(C=10.0, class_weight=None, max_iter=20000, dual="auto", random_state=42)` (val F1 `0.9552`, PR-AUC `0.9915`, Recall `0.9926`).

---

## 4. Official Test Results & Resource Cost (RQ1)

Refitted once on 100% of the official training set (`175,341` rows) and evaluated on the untouched official test set (`82,332` rows) ([results/metrics/official_test_metrics.json](results/metrics/official_test_metrics.json), [results/predictions/official_test_predictions.csv](results/predictions/official_test_predictions.csv)):

| Accuracy | Precision | Attack Recall | Attack F1 | ROC-AUC | PR-AUC (AP) | FPR | Wall Time | CPU Time | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.8128`** | **`0.7516`** | **`0.9857`** | **`0.8529`** | **`0.9542`** | **`0.9646`** | **`0.3991`** | **`27.64 s`** | **`26.47 s`** | **`536.32 MB`** |

- **Official Test Confusion Matrix (`results/plots/confusion_matrix.png`):** `TN = 22,233`, `FP = 14,767`, `FN = 646`, `TP = 44,686`.
- **Key Takeaway:** Catches `98.57%` of attacks (only `646` missed) with strong ranking quality (`PR-AUC 0.9646`, `ROC-AUC 0.9542`), but produces a high false-alarm rate (`39.91%`, `14,767` false positives) at the default `decision_score >= 0` boundary.

---

## 5. Feature Relevance (RQ2)

Computed via validation Attack-F1 permutation importance (`n_repeats=5`, **42 original unencoded features**, [results/metrics/permutation_importance.csv](results/metrics/permutation_importance.csv)):

| Rank | Feature | Mean Val F1 Drop (± std) | Rank | Feature | Mean Val F1 Drop (± std) |
|---:|---|---:|---:|---|---:|
| 1 | `proto` | `0.182087 ± 0.001142` | 6 | `ct_srv_dst` | `0.048375 ± 0.000969` |
| 2 | `dttl` | `0.142118 ± 0.001671` | 7 | `sttl` | `0.020283 ± 0.000680` |
| 3 | `state` | `0.096870 ± 0.000855` | 8 | `dloss` | `0.018567 ± 0.000390` |
| 4 | `dload` | `0.082970 ± 0.000965` | 9 | `dmean` | `0.016223 ± 0.000241` |
| 5 | `service` | `0.049387 ± 0.000294` | 10 | `dwin` | `0.016095 ± 0.000504` |

Protocol (`proto`), destination TTL (`dttl`), connection state (`state`), destination load (`dload`), and `service` drive linear SVM separation.

---

## 6. Rare Attack Detection & Class Weighting (RQ3)

Evaluated post-prediction on official test predictions ([results/metrics/per_category_recall.csv](results/metrics/per_category_recall.csv)) and compared with validation-only `None` vs. `balanced` weighting ([results/metrics/class_weight_category_recall_wide.csv](results/metrics/class_weight_category_recall_wide.csv)):

| Attack Category | Test Rows | Detected | Missed | Official Test Recall | Val `None` vs. `balanced` Recall |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Worms` *(rarest)* | `44` | `44` | `0` | `1.0000` | `1.0000` vs. `1.0000` (`0.00 pp`) |
| `Shellcode` | `378` | `377` | `1` | `0.9974` | `0.9956` vs. `0.9467` (`-4.89 pp`) |
| `Backdoor` | `583` | `581` | `2` | `0.9966` | `0.9936` vs. `0.9713` (`-2.23 pp`) |
| **`Analysis`** | `677` | `637` | `40` | **`0.9409`** | `0.9976` vs. `0.9668` (`-3.08 pp`) |
| `Reconnaissance` | `3,496` | `3,488` | `8` | `0.9977` | `0.9977` vs. `0.9822` (`-1.55 pp`) |
| `DoS` | `4,089` | `4,050` | `39` | `0.9905` | `0.9952` vs. `0.9839` (`-1.13 pp`) |
| **`Fuzzers`** | `6,062` | `5,763` | `299` | **`0.9507`** | `0.9668` vs. `0.7738` (`-19.30 pp`) |
| `Exploits` | `11,132` | `10,903` | `229` | `0.9794` | `0.9951` vs. `0.9804` (`-1.47 pp`) |
| `Generic` | `18,871` | `18,843` | `28` | `0.9985` | `0.9998` vs. `0.9985` (`-0.12 pp`) |

- **Key Finding:** Rare categories achieved near-perfect recall (`Worms` `100%`, `Shellcode` `99.74%`, `Backdoor` `99.66%`), while `Analysis` (`94.09%`) and `Fuzzers` (`95.07%`) had the lowest recall. On validation, `class_weight="balanced"` lowered recall in 8 of 9 categories (most sharply `Fuzzers`, `-19.30 pp`) because up-weighting the minority Normal class shifts the linear hyperplane away from Attack predictions.

---

## 7. Limitations

- **High false-alarm rate (`39.91%` FPR):** Linear hyperplane with default `class_weight=None` over-flags normal traffic on the shifted official test distribution (`14,767` false positives).
- **Nonlinear kernel scalability:** RBF SVM could only be tested on a `5,000`-row diagnostic subset and is not directly comparable to full-data `LinearSVC`.
- **Uncalibrated scores & sample size:** `decision_function` outputs are uncalibrated margins; `Worms` (`44` test rows) has limited statistical sample size; RSS memory is sampled periodically and hardware-dependent.
