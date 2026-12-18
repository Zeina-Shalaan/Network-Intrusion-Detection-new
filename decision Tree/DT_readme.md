# Decision Tree Classifier
---
## 1. Folder Structure & How to Run

```text
decision Tree/
├── data/processed/     # Encoded feature lists & local joblib bundles (gitignored)
├── experiments/              # experiment_log.csv (29 runs), hyperparameter_comparison.csv
├── research/                  # algorithm_research.md
├── results/                   # EDA/exp/final plots, metrics JSON, predictions CSV, RQ1–RQ3 CSVs, tree rules
├── saved_model/               # Local baseline/final DT & preprocessor joblibs (gitignored)
├── src/
│   ├── eda.py                 # Exploratory data analysis & EDA figures
│   ├── preprocessing.py       # Stratified 80/20 split & leakage-free OneHotEncoder pipeline
│   ├── train.py               # Baseline, 5 hyperparameter experiments, full-train refit
│   └── evaluate.py        # Official test evaluation, RQ2, RQ3, and tree rule export
└── DT_readme.md
```

Run from inside `decision Tree/` using the root virtual environment (`../.venv`, Python `3.11.9`, dependencies in `../requirements.txt`, `RANDOM_STATE = 42`):

```powershell
..\.venv\Scripts\python.exe src\eda.py
..\.venv\Scripts\python.exe src\preprocessing.py
..\.venv\Scripts\python.exe src\train.py
..\.venv\Scripts\python.exe src\evaluate.py
```

---

## 2. Dataset, EDA & Preprocessing

- **Splits:** Official train = `175,341 × 45` (`56,000` Normal = `31.94%`, `119,341` Attack = `68.06%`); Official test = `82,332 × 45` (`37,000` Normal = `44.94%`, `45,332` Attack = `55.06%`).
- **Columns:** Dropped `id` (sequential index with strong label-order leakage: `+0.727` train / `-0.387` test). Excluded `attack_cat` from inputs and kept it row-aligned for post-prediction RQ3 analysis only. Used all **42 predictive features** (`3` categorical: `proto`, `service`, `state`; `39` numerical).
- **Hygiene:** `0` missing (`NaN`), `0` infinite values. Retained `service = '-'` as a valid category, kept identical 42-feature rows (`74,301` train / `28,386` test) to reflect real repeated traffic, and kept heavy right-skewed outliers (e.g., `sbytes`, `dur`).
- **Unseen test categories:** `state` contains `'ACC'` and `'CLO'` in test only — handled safely via `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Leakage prevention:** Split training data 80/20 (`140,272` train / `35,069` val) with `stratify=attack_cat, random_state=42` so even rare `Worms` (`104` train / `26` val) were proportionally represented. Numerical features were passed through **unscaled** (scaling not required for trees), yielding `194` encoded features. Encoders were fitted strictly on training data; the official test set remained untouched until final evaluation.

---

## 3. Hyperparameter Tuning & Final Selection (Validation Set)

All 29 runs are logged in [experiments/experiment_log.csv](experiments/experiment_log.csv) and ranked across 26 unique configurations in [experiments/hyperparameter_comparison.csv](experiments/hyperparameter_comparison.csv). Pre-test selection targeted maximum validation F1 and Attack Recall within `FPR <= 8%`:

- **`max_depth` (`[3, 5, 8, 10, 12, 15, 20, None]`):** Unrestricted (`None`, depth `40`, `4,793` leaves) overfit (`99.83%` train vs. `94.88%` val accuracy). `max_depth=20` (`2,438` leaves) peaked at `0.9654` val F1 and `7.72%` FPR.
- **`criterion` (`gini` vs. `entropy`):** Very close at `depth=20`; `gini` led on F1 (`0.9654` vs. `0.9646`) and Recall (`0.9669` vs. `0.9628`), while `entropy` had slightly lower FPR (`0.0713`).
- **`min_samples_split` (`[2..200]`) & `min_samples_leaf` (`[1..100]`):** Larger thresholds shrank leaf count (`2,438 → 287`) and lifted val PR-AUC (`0.9781 → 0.9944`), but raised FPR (`7.72% → 10.10%`). Defaults (`2`, `1`) retained best F1 and lowest FPR.
- **`class_weight` (`None` vs. `"balanced"`):** At `depth=20`, `"balanced"` cut val FPR (`7.72% → 4.59%`) and lifted Precision (`96.39% → 97.78%`), while lowering Attack Recall (`96.69% → 94.66%`) and F1 (`0.9654 → 0.9619`).

**Final Selected Configuration:**  
`DecisionTreeClassifier(criterion="gini", max_depth=20, min_samples_split=2, min_samples_leaf=1, class_weight=None, random_state=42)`

---

## 4. Baseline vs. Final Official Test Results (RQ1)

| Stage | Split Evaluated | Depth / Leaves | Train Time | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (Default) | Validation (`35,069`) | `40` / `4,793` | `2.43 s` | `0.9488` | `0.9632` | `0.9615` | `0.9623` | `0.0782` | `0.9431` | `0.9535` |
| Selected (Option A) | Validation (`35,069`) | `20` / `2,438` | `1.58 s` | `0.9528` | `0.9639` | `0.9669` | `0.9654` | `0.0772` | `0.9718` | `0.9781` |
| **Final (100% Train)** | **Official Test (`82,332`)** | **`20` / `3,027`** | **`2.81 s`** | **`0.8698`** | **`0.8302`** | **`0.9599`** | **`0.8903`** | **`0.2405`** | **`0.8972`** | **`0.8657`** |

- **Official Test Confusion Matrix (`results/final_confusion_matrix.png`):** `TN = 28,100`, `FP = 8,900`, `FN = 1,819`, `TP = 43,513`.
- **Key Takeaway:** Catches `95.99%` of attacks (`43,513 / 45,332`) with fast training (`2.81 s`), while test FPR rises from `7.72%` (val) to `24.05%` due to UNSW-NB15's train-to-test shift (Normal traffic rises from `31.94%` to `44.94%`, plus unseen test `state` values).
- **Files:** [results/rq1_summary.csv](results/rq1_summary.csv), [results/final_test_metrics.json](results/final_test_metrics.json), [results/test_predictions.csv](results/test_predictions.csv), `results/final_roc_curve.png`, `results/final_pr_curve.png`.

---

## 5. Feature Relevance (RQ2)

Measured via built-in Gini importance (`194` encoded features) and validation Attack-F1 permutation importance (`n_repeats=10`, **42 original unencoded features**) ([results/rq2_feature_importance.png](results/rq2_feature_importance.png)):

| Rank | Built-in Gini (`rq2_builtin_importance_top10.csv`) | Gini Score | Permutation (`rq2_permutation_importance_top10.csv`) | Val F1 Drop (± std) |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `sttl` | `0.7167` | `sttl` | `0.2264 ± 0.0016` |
| 2 | `ct_srv_dst` | `0.0646` | `stcpb` | `0.0904 ± 0.0008` |
| 3 | `sbytes` | `0.0473` | `ct_dst_sport_ltm` | `0.0858 ± 0.0006` |
| 4 | `smean` | `0.0287` | `sbytes` | `0.0805 ± 0.0008` |
| 5 | `ct_srv_src` | `0.0124` | `smean` | `0.0348 ± 0.0008` |
| 6 | `ct_dst_src_ltm` | `0.0087` | `ct_srv_dst` | `0.0192 ± 0.0008` |
| 7 | `sinpkt` | `0.0079` | `ct_srv_src` | `0.0162 ± 0.0006` |
| 8 | `tcprtt` | `0.0071` | `dtcpb` | `0.0146 ± 0.0004` |
| 9 | `dload` | `0.0070` | `sinpkt` | `0.0123 ± 0.0004` |
| 10 | `state_CON` | `0.0068` | `dinpkt` | `0.0117 ± 0.0005` |

`sttl` dominates both methods (`71.67%` Gini; `-22.64%` F1 drop), while permutation importance surfaces TCP/connection-count features (`stcpb`, `ct_dst_sport_ltm`, `sbytes`, `smean`) critical for F1.

---

## 6. Rare Attack Detection & Class Weighting (RQ3)

Evaluated post-prediction on [results/test_predictions.csv](results/test_predictions.csv) ([results/rq3_category_recall.csv](results/rq3_category_recall.csv), [results/rq3_rare_attack_recall.png](results/rq3_rare_attack_recall.png)):

| Attack Category | Train | Test | Final (`None`) Recall | `balanced` Recall | Diff |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Worms` *(rarest)* | `130` | `44` | `0.9773` (`43/44`) | `1.0000` (`44/44`) | `+0.0227` |
| `Shellcode` | `1,133` | `378` | `0.9550` (`361/378`) | `0.9497` | `-0.0053` |
| `Backdoor` | `1,746` | `583` | `0.9931` (`579/583`) | `0.9931` | `0.0000` |
| `Analysis` | `2,000` | `677` | `0.9409` (`637/677`) | `0.9926` | `+0.0517` |
| `Reconnaissance` | `10,491` | `3,496` | `0.9900` (`3,461/3,496`) | `0.9880` | `-0.0020` |
| `DoS` | `12,264` | `4,089` | `0.9897` (`4,047/4,089`) | `0.9917` | `+0.0020` |
| **`Fuzzers`** | `18,184` | `6,062` | **`0.7862`** (`4,766/6,062`) | **`0.7517`** | `-0.0345` |
| `Exploits` | `33,393` | `11,132` | `0.9766` (`10,871/11,132`) | `0.9807` | `+0.0041` |
| `Generic` | `40,000` | `18,871` | `0.9935` (`18,748/18,871`) | `0.9929` | `-0.0006` |

- **Key Finding:** Rare categories were detected strongly (`95.5%–99.3%`), including `Worms` (`97.73%`). **`Fuzzers`** was the hardest category (`78.62%` recall), causing `1,296` of `1,819` (`71.2%`) missed attacks due to heavy overlap with Normal traffic.
- **`class_weight="balanced"`** rebalances Normal vs. Attack overall (not the 9 sub-categories): it improved `Analysis` (`+5.17%`) and `Worms` (`100%`) while lowering `Fuzzers` (`-3.45%`).

---

## 7. Interpretability & Limitations

- **Interpretability:** Top-3 split rules are exported in [results/final_tree_top3.png](results/final_tree_top3.png) and [results/tree_top_rules.txt](results/tree_top_rules.txt) (root split `sttl <= 61.00`). Example traced paths in [results/decision_paths_examples.txt](results/decision_paths_examples.txt) show a `Worms` attack (Test Row #387) flagged in 14 splits (`P(Attack) = 1.0`) and Normal traffic (Test Row #1) cleared in 20 splits (`P(Attack) = 0.25`).
- **Limitations:** Elevated test FPR (`24.05%` vs. `7.72%` val) under train-to-test shift; single-tree variance and deep paths (`depth=20`, `3,027` leaves) on borderline flows; persistent `Fuzzers` overlap with Normal traffic; heavy reliance on `sttl` (a suspected UNSW-NB15 testbed characteristic).
