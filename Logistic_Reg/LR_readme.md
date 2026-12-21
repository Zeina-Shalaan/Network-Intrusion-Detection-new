# Logistic Regression — Network Intrusion Detection (UNSW-NB15)

---

## 1. Folder Structure & How to Run

```text
Logistic_Reg/
├── data/analysis/             # Row-aligned cleaned attack_cat files (analysis only)
├── results/                   # Metrics, predictions, coefficients, permutation importance, plots
├── saved_model/               # Local fitted preprocessor & LR models (gitignored)
├── src/
│   ├── eda.py                               # Exploratory data analysis & aligned attack_cat export
│   ├── preprocessing.py                     # StandardScaler + OneHotEncoder (fit on train only)
│   ├── train.py                             # 24-model grid search & validation threshold tuning (80/20)
│   ├── evaluate.py                          # Official test evaluation of 80%-split model (threshold 0.3)
│   └── logistic_regression_full_train.py    # Full-train (175,341 rows, threshold 0.5) run used in team comparison
└── LR_readme.md
```

Run from the repository root using the root virtual environment (`.venv`, Python `3.11.9`, dependencies in `../requirements.txt`, `RANDOM_STATE = 42`):

```powershell
.\.venv\Scripts\python.exe Logistic_Reg\src\eda.py
.\.venv\Scripts\python.exe Logistic_Reg\src\train.py
.\.venv\Scripts\python.exe Logistic_Reg\src\evaluate.py
# Full-training-set (175,341 rows, default 0.5 threshold) workflow used in the 4-model comparison:
.\.venv\Scripts\python.exe Logistic_Reg\src\logistic_regression_full_train.py
```

---

## 2. Dataset, EDA & Preprocessing

- **Splits & Prior Shift:** Official train = `175,341 × 45` (`68.06%` Attack / `31.94%` Normal); Official test = `82,332 × 45` (`55.06%` Attack / `44.94%` Normal). Because train and test class priors differ, validation precision overstates official test precision.
- **Columns:** Dropped `id` (strictly monotonic row index; mean label jumps from `0.000` in deciles `0–1` to `1.000` in deciles `7–9`, and test resets `id` to `1` — pure leakage). Kept `attack_cat` strictly outside model inputs (saved row-aligned in `data/analysis/` for RQ3). Used **42 raw features**: `39` numerical + `3` categorical (`proto`, `service`, `state`).
- **Hygiene & Imbalance:** `0` missing values and `0` `±inf` values. Identical 42-feature rows (`74,301 / 175,341 = 42.38%` in train) were retained to keep the official benchmark intact (documented as a limitation). Three categories (`Generic`, `Exploits`, `Fuzzers`) account for `91,577 / 119,341` (`77%`) of training attacks, whereas `Worms` has `130` train (`28` val, `44` test) and `Shellcode` has `1,133` train (`378` test).
- **Preprocessing (`src/preprocessing.py`):** `StandardScaler` on all `39` numerical features (required because L1/L2 penalties depend on scale) + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `proto`, `service`, `state` → **`192` encoded features**. Fitted strictly on the 80% training split (`140,272` train / `35,069` val, stratified on `label`, `seed=42`); verified leakage-free via a scaler-mean self-test in `src/eda.py`.

---

## 3. Hyperparameter Experiments & Final Selection (Validation Set)

Ran a 24-model validation grid (`C ∈ {0.001, 0.01, 0.1, 1, 10, 100}` × `penalty ∈ {l1, l2}` × `class_weight ∈ {None, "balanced"}`, solver `liblinear`, `max_iter=2000`; full log in [results/hyperparameter_comparison.csv](results/hyperparameter_comparison.csv)):

- **Baseline (`C=1`, L2, default weight, val, `thr=0.5`):** Accuracy `0.936`, Precision `0.924`, Recall `0.988`, F1 `0.955`, FPR `0.174`, ROC-AUC `0.984`, PR-AUC `0.992`.
- **Effect of `C` & Regularization:** Very strong penalty (`C=0.001`) hurts (`PR-AUC 0.9863`), while `C >= 0.1` plateaus (`0.9916–0.9926`). L1 and L2 score nearly identically, with L1 at `C=1` using only `63 / 192` non-zero coefficients, but L2 trains ~5× faster (`~30 s` vs. `130–212 s`).
- **Effect of `class_weight` (val, `C=100`, L2, `thr=0.5`):** Because Attack is the `68%` majority, `"balanced"` down-weights attacks and cuts validation FPR from `16.7%` to `10.3%` (`Precision 0.9266 → 0.9518`, `Recall 0.9876 → 0.9496`, `PR-AUC 0.9922 → 0.9926`).
- **Selected Configuration (highest validation PR-AUC = `0.9926`):**  
  `LogisticRegression(C=100.0, penalty="l2", class_weight="balanced", solver="liblinear", max_iter=2000, random_state=42)`

---

## 4. Official Test Results & Threshold Trade-Off (RQ1)

Two evaluations of the exact same selected model (`C=100`, L2, `balanced`) are saved in `results/`:
1. **Full-train default threshold (`0.5`, `175,341` rows — used in the 4-model team comparison)** via `src/logistic_regression_full_train.py` ([results/lr_final_test_metrics.csv](results/lr_final_test_metrics.csv), [results/lr_final_test_predictions.csv](results/lr_final_test_predictions.csv)).
2. **80%-split validation-tuned threshold (`0.3`, `140,272` rows — threshold trade-off study)** via `src/train.py` & `src/evaluate.py` ([results/metrics.json](results/metrics.json), [results/threshold_tradeoff.csv](results/threshold_tradeoff.csv)).

| Evaluation Run | Threshold | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC | Train Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Train (`175,341` rows, team comparison)** | **`0.5`** | **`0.8391`** | **`0.8055`** | **`0.9330`** | **`0.8646`** | **`0.2759`** | **`0.9571`** | **`0.9681`** | **`28.71 s`** |
| 80% Split (`140,272` rows, val-tuned F1) | `0.3` | `0.8144` | `0.7563` | `0.9781` | `0.8530` | `0.3861` | `0.9568` | `0.9677` | `29.9 s` |
| 80% Split (`140,272` rows, default weight) | `0.5` | `0.8142` | `0.7569` | `0.9761` | `0.8526` | `0.3842` | `0.9566` | `0.9670` | `24.6 s` |

- **Official Test Confusion Matrix (Full Train, `thr=0.5`, `results/lr_final_test_confusion_matrix.png`):** `TN = 26,790`, `FP = 10,210`, `FN = 3,036`, `TP = 42,296`.
- **Threshold Trade-Off Insight:** Ranking quality stays strong (`PR-AUC 0.9681`, `ROC-AUC 0.9571`), so operating point choice drives the alert trade-off. Lowering the threshold to `0.3` raised test recall (`93.3% → 97.8%`) but added `+4,077` false alarms (`FPR 27.6% → 38.6%`) and lowered F1 (`0.8646 → 0.8530`) because validation had more attacks (`68%`) than test (`55%`).

---

## 5. Feature Relevance (RQ2)

- **Linear Coefficients (selected config fit on the 80% split; [results/lr_coefficients.csv](results/lr_coefficients.csv), `results/lr_coefficients.png`):** Strongest negative (normal-leaning) weights are `proto_tcp` (`-56.57`), `dload` (`-17.04`), `proto_igmp` (`-13.82`), `dloss` (`-11.66`), `state_CON` (`-10.33`), `proto_arp` (`-10.23`); strongest positive (attack-leaning) weights are `state_RST` (`+43.55`), `dttl` (`+28.03`), `dpkts` (`+16.52`), `service_dns` (`+6.32`). Under weak regularization (`C=100`), correlated one-hot columns can trade weight off against each other, making permutation importance more reliable.
- **Validation Permutation Importance (42 original raw features, `n_repeats=5`):**
  - **PR-AUC drop ([results/lr_permutation_importance.csv](results/lr_permutation_importance.csv), `results/lr_permutation_importance.png`):** Top 10 = `proto`, `dttl`, `state`, `service`, `dpkts`, `dloss`, `dload`, `dmean`, `ct_state_ttl`, `ct_src_dport_ltm`.
  - **Attack-F1 drop (in `../comparison/permutation_importance.csv` for 4-model comparability):** Top 10 = `proto`, `dttl`, `state`, `service`, `dload`, `ct_srv_dst`, `dpkts`, `sttl`, `ct_state_ttl`, `dmean`.
- **Takeaway:** Connection type (`proto`, `state`, `service`) and destination behavior (`dttl`, `dload`, `dpkts`, `dmean`) drive Logistic Regression predictions. Heavy reliance on `dttl` is likely partly a UNSW-NB15 testbed artifact.

---

## 6. Rare Attack Detection & Class Weighting (RQ3)

Evaluated post-prediction across all 9 attack categories ([results/lr_final_test_per_category_recall.csv](results/lr_final_test_per_category_recall.csv) for full-train `0.5`, plus [results/per_category_recall.csv](results/per_category_recall.csv) for tuned `0.3`):

| Attack Category | Test Rows | Full-Train `0.5` Recall (Team Comparison) | 80%-Split Tuned `0.3` Recall |
| :--- | ---: | ---: | ---: |
| `Worms` *(rarest)* | `44` | `0.9318` (`41/44`) | `0.9773` |
| `Shellcode` | `378` | `0.9524` (`360/378`) | `0.9894` |
| `Backdoor` | `583` | `0.9863` (`575/583`) | `0.9897` |
| `Analysis` | `677` | `0.9143` (`619/677`) | `0.9143` |
| `Reconnaissance` | `3,496` | `0.9748` (`3,408/3,496`) | `0.9966` |
| `DoS` | `4,089` | `0.9628` (`3,937/4,089`) | `0.9814` |
| **`Fuzzers`** | `6,062` | **`0.7003`** (`4,245/6,062`) | **`0.9273`** |
| `Exploits` | `11,132` | `0.9253` (`10,300/11,132`) | `0.9660` |
| `Generic` | `18,871` | `0.9968` (`18,811/18,871`) | `0.9989` |

- **Key Finding:** Rare attack categories (`Worms` `93.2%`, `Shellcode` `95.2%`, `Backdoor` `98.6%`) were detected reliably despite tiny counts. **`Fuzzers`** (`6,062` rows) was the hardest category (`70.0%` at `0.5`) because fuzzing traffic closely overlaps normal traffic across a linear decision boundary.
- **Class Weighting Effect:** At a shared `0.5` threshold ([results/lr_class_weighting_category_comparison.csv](results/lr_class_weighting_category_comparison.csv)), `"balanced"` cut `Fuzzers` validation recall by `20.0 pp` while cutting false alarms; when each weighting used its own tuned threshold, per-category recall differed by `<= 2.3 pp`, showing class weighting mainly acts as a threshold shift.

---

## 7. Limitations

- **Linear boundary:** Cannot capture nonlinear feature interactions separating `Fuzzers` and borderline Normal traffic.
- **Train-to-test shift & duplicates:** Prior shift (`68% → 55%` attacks) and retained duplicate rows (`42.4%` of train) make validation scores optimistic and cause validation-tuned thresholds (`0.3`) to over-flag normal test traffic.
- **Small rare-class samples & testbed artifacts:** `Worms` (`n=44` test) carries wide sampling uncertainty; strong `dttl`/`sttl` reliance reflects UNSW-NB15 lab routing characteristics.
- **Weakly regularized coefficients:** At `C=100`, one-hot coefficient magnitudes are collinear and less reliable than permutation importance.
