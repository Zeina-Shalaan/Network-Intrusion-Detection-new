# Network Intrusion Detection Using a Decision Tree Classifier (UNSW-NB15)

**Author:** Maya Shalash (Person 2 — Decision Tree Workstream)  
**Project:** Network Intrusion Detection Using Machine Learning (Team of 4: Logistic Regression, Decision Tree, SVM, Random Forest)  
**Task:** Supervised Binary Classification (`0` = Normal, `1` = Attack)  

---

## 1. Introduction
Modern computer networks carry massive volumes of traffic every second, making manual inspection of every packet impossible. Network Intrusion Detection Systems (NIDS) monitor connection metadata and alert security teams when traffic behaves maliciously. Machine learning models can learn patterns separating benign traffic from cyberattacks directly from historical connection logs. This individual report documents the design, experiments, evaluation, and interpretation of the **Decision Tree Classifier** on the UNSW-NB15 benchmark dataset as part of a four-model team study.

---

## 2. Problem Statement
Traditional rule-based firewalls struggle to keep up with varied and evolving network attacks. In an operational Security Operations Center (SOC), an effective ML-based detector must balance two competing security goals:
- **High Attack Detection (Recall):** Missing real intrusions leaves systems exposed.
- **Low False Alarms (False Positive Rate / Precision):** Flagging too many normal user connections overwhelms analysts with alert fatigue.

Furthermore, security analysts need models they can **audit and explain**, rather than opaque black boxes. This work investigates how a Decision Tree performs under realistic train-to-test evaluation while maintaining transparency.

---

## 3. Research Objective
The main objective of this workstream is to build an **interpretable binary Decision Tree classifier** (`0` = Normal, `1` = Attack) and study how **tree complexity** and **class weighting** affect intrusion detection. Specifically, this report answers three shared team research questions:
- **RQ1 (Model Performance):** How well does the Decision Tree balance Precision, Attack Recall, F1-score, ROC-AUC, PR-AUC, and False Positive Rate?
- **RQ2 (Feature Relevance):** Which network traffic features contribute most to intrusion detection under both built-in Gini importance and validation permutation importance?
- **RQ3 (Rare Attack Detection):** How does sub-class imbalance across the nine UNSW-NB15 attack categories affect detection recall under binary classification?

---

## 4. Dataset Description
We use the official pre-split **UNSW-NB15** CSV files stored untouched in `data/raw/`:
- **Official Training Set (`UNSW_NB15_training-set.csv`):** `175,341` connection records × `45` columns (`56,000` Normal = `31.94%`, `119,341` Attack = `68.06%`).
- **Official Testing Set (`UNSW_NB15_testing-set.csv`):** `82,332` connection records × `45` columns (`37,000` Normal = `44.94%`, `45,332` Attack = `55.06%`).

> **Note on Feature Count:** While the full raw 2.54M-record UNSW-NB15 release describes 49 attributes (including IP addresses, ports, and timestamps), the official pre-split training and testing CSVs contain **45 columns**: `id`, **42 predictive traffic features** (`3` categorical: `proto`, `service`, `state`; `39` numerical), `attack_cat`, and `label`.

| Column Role | Column(s) | Treatment |
| :--- | :--- | :--- |
| Binary Target | `label` | `0` = Normal, `1` = Attack (positive class) |
| Attack Sub-Category | `attack_cat` | **Excluded from model inputs**; preserved row-aligned for RQ3 only |
| Row Identifier | `id` | **Dropped** (sequential index `1..N` with strong label-order correlation: `+0.727` train, `-0.387` test) |
| Predictive Inputs | 42 traffic features | `proto`, `service`, `state` (categorical) + 39 numerical flow/timing/count features |

---

## 5. Exploratory Data Analysis (EDA)
Exploratory checks were conducted in [notebooks/eda.ipynb](notebooks/eda.ipynb) primarily on the training set (plus structural/hygiene verification on the testing set without peeking at test correlations for tuning):

1. **Data Hygiene:** Both sets contain **`0` missing (`NaN`) values**, **`0` infinite values**, and **`0` empty strings**. The `service` column uses `'-'` as an explicit "no specific service" category (`94,168` rows / `53.71%` in train; `47,153` rows / `57.27%` in test), which is retained as a valid category.
2. **Duplicate Traffic Rows:** Exact full-row duplicates are `0` (because `id` is unique), while `74,301` training rows and `28,386` testing rows share identical 42-feature values. Because repeated identical probes/floods represent real network behavior, duplicates were **kept**.
3. **Class & Attack-Category Imbalance:** While binary `Attack (1)` outnumbers `Normal (0)` overall (`68.06%` vs `31.94%` in train), the nine attack categories in `attack_cat` are heavily imbalanced—ranging from `Generic` (`40,000` train / `18,871` test) down to `Worms` (`130` train / `44` test, `0.07%` of training).  
   - Visuals: `results/eda_target_distribution.png`, `results/eda_attack_categories.png`
4. **Unseen Test Categories:** `proto` (`133` train / `131` test) and `service` (`13` / `13`) have no unseen test values, whereas `state` (`9` train / `7` test) contains **`'ACC'`** and **`'CLO'`** in the test set that do not appear in training—requiring safe unknown-category handling (`results/eda_categorical_features.png`).
5. **Skewness & Outliers:** Numerical traffic features such as `sbytes` (median `430`, mean `8,844.84`, max `12,965,233`) and `dur` (median `0.00158s`, max `60.0s`) are heavily right-skewed (`8.98%–16.04%` IQR outliers on key features; `results/eda_numerical_distributions.png`, `results/eda_outliers_boxplot.png`). Outliers were **not deleted** because extreme byte/rate bursts carry real attack signals.
6. **Linear Correlations:** On training data, `sttl` (`+0.6927`), `ct_state_ttl` (`+0.5777`), `dload` (`-0.3937`), `ct_dst_sport_ltm` (`+0.3572`), and `dmean` (`-0.3418`) showed the strongest linear correlation with `label` (`results/eda_correlation_heatmap.png`).

---

## 6. Preprocessing Methodology
Implemented independently in [src/preprocessing.py](src/preprocessing.py) following the shared team protocol:

1. **Leakage Prevention & Splitting:**
   - Dropped `id` and separated `label` and whitespace-stripped `attack_cat` before any encoding.
   - Split `UNSW_NB15_training-set.csv` into **80% training (`140,272` rows)** and **20% validation (`35,069` rows)** using `train_test_split(..., stratify=attack_cat, random_state=42)`. Stratifying on `attack_cat` preserved both the exact `68.06%` Attack ratio and proportional representation of rare attacks (e.g., `104` train / `26` validation `Worms` rows).
   - Kept `UNSW_NB15_testing-set.csv` (`82,332` rows) completely untouched during model development and tuning.
2. **Categorical Encoding & Unscaled Numericals:**
   - Built a `ColumnTransformer` applying `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` to `['proto', 'service', 'state']` and `"passthrough"` (no feature scaling, per Decision Tree protocol) to all `39` numerical columns, yielding **`194` consistent features** (`155` one-hot + `39` numerical).
   - Fitted the encoder **only on training data** (`fit_transform`), then applied `.transform()` to validation and testing data.
   - Saved fitted preprocessors (`saved_model/preprocessor_dev.joblib` for 80% dev, `saved_model/preprocessor_final.joblib` for 100% full training) and feature lists (`data/processed/feature_names.txt`, `data/processed/final_feature_names.txt`).

---

## 7. Decision Tree Methodology
A **Decision Tree Classifier** learns a hierarchy of axis-aligned threshold rules (e.g., `sttl <= 61.0`) from labeled training traffic:
- **Splitting Criteria:** At each node, the algorithm chooses the feature and threshold minimizing child impurity—either **Gini Impurity** ($\text{Gini} = 1 - (p_0^2 + p_1^2)$) or **Entropy / Information Gain** ($H = -(p_0 \log_2 p_0 + p_1 \log_2 p_1)$).
- **Complexity & Pre-Pruning:** Unrestricted trees split until leaves are pure, memorizing noise (overfitting). Pre-pruning parameters (`max_depth`, `min_samples_split`, `min_samples_leaf`) stop overly deep or tiny branches early.
- **Class Weighting:** Setting `class_weight="balanced"` weights each binary class inversely to frequency ($w_c = N / (2 N_c)$). Because Normal (`31.94%`) is smaller than Attack (`68.06%`) in training data, `"balanced"` penalizes false alarms on Normal traffic more heavily (~`1.57` vs `0.73`).

---

## 8. Experimental Setup
- **Environment:** Python `3.11.9` (`.venv`), `scikit-learn 1.9.1`, `pandas 3.1.2`, `numpy 2.4.6`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `joblib 1.6.0`.
- **Reproducibility:** Fixed `RANDOM_STATE = 42` across splitting, model training, and permutation runs.
- **Pre-Test Selection Rule:** Models were compared strictly on validation data (`35,069` rows). Consistent with the team decision rule, we targeted the highest Attack Recall and F1-score while keeping validation **`FPR <= 8%`** and Precision high.

---

## 9. Hyperparameter Experiments (Validation Set)
All 29 runs (including weaker settings) are logged in [experiments/experiment_log.csv](experiments/experiment_log.csv) and ranked across 26 unique configurations in [experiments/hyperparameter_comparison.csv](experiments/hyperparameter_comparison.csv).

1. **Experiment 1 — `max_depth` (`[3, 5, 8, 10, 12, 15, 20, None]`, `results/exp1_max_depth.png`):**
   - Shallow trees (`depth=3`) underfit with `100%` Recall but `23.77%` FPR (`F1 = 0.9472`).
   - Unrestricted (`None`, grew to `depth=40`, `4,793` leaves) overfit (`99.83%` train vs. `94.88%` val accuracy, `F1 = 0.9623`, `PR-AUC = 0.9535`).
   - **`max_depth = 20`** (`2,438` leaves) achieved the highest validation accuracy (`0.9528`), F1 (`0.9654`), and lowest FPR (`0.0772`).
2. **Experiment 2 — `criterion` (`gini` vs. `entropy` at depths `10, 15, 20, None`, `results/exp2_criterion.png`, `results/exp2_precision_recall.png`):**
   - Both criteria performed closely (`0.9646` vs. `0.9654` F1 at `depth=20`). `gini` (`depth=20`) led in validation F1 (`0.9654`) and Recall (`0.9669`), whereas `entropy` (`depth=20`) produced slightly fewer leaves (`2,059`) and lower FPR (`0.0713` vs. `0.0772`).
3. **Experiment 3 — `min_samples_split` (`[2, 10, 20, 50, 100, 200]` at `depth=20`, `results/exp3_min_samples_split.png`):**
   - Increasing `min_samples_split` from `2` to `200` shrank leaves from `2,438` to `447`, reduced the train–val gap (`0.9783 → 0.9562` train), and lifted `PR-AUC` (`0.9781 → 0.9944`), at the cost of higher FPR (`0.0772 → 0.0966`). `min_samples_split = 2` retained the best F1 (`0.9654`) and lowest FPR (`0.0772`).
4. **Experiment 4 — `min_samples_leaf` (`[1, 5, 10, 25, 50, 100]` at `depth=20`, `results/exp4_min_samples_leaf.png`):**
   - Increasing `min_samples_leaf` from `1` to `100` shrank leaves (`2,438 → 287`) and raised `PR-AUC` (`0.9781 → 0.9943`), but slightly increased FPR (`0.0772 → 0.1010`) and lowered F1 (`0.9654 → 0.9624`). `min_samples_leaf = 1` remained best on F1 and FPR.
5. **Experiment 5 — `class_weight` (`None` vs. `"balanced"` at depths `10, 15, 20, None`, `results/exp5_class_weight.png`):**
   - At `depth=20`, `"balanced"` cut validation FPR nearly in half (`0.0772 → 0.0459`) and raised Precision (`0.9639 → 0.9778`), while lowering Attack Recall (`0.9669 → 0.9466`) and F1 (`0.9654 → 0.9619`).

**Final Configuration Selected (Option A):** `criterion="gini"`, `max_depth=20`, `min_samples_split=2`, `min_samples_leaf=1`, `class_weight=None`, `random_state=42` — ranked **#1** by validation F1 (`0.9654`), maximizing Attack Recall (`0.9669`) within our pre-test `FPR <= 8%` target (`7.72%`).

---

## 10. Baseline Model vs. Final Model
Validation metrics (on `35,069` held-out training rows) are reported **separately** from the one-time official test evaluation (on `82,332` unseen test rows):

| Model Stage | Data Split Evaluated | Depth / Leaves | Train Time | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Default)** | Validation (`35,069`) | `40` / `4,793` | `2.4270s` | `0.9488` | `0.9632` | `0.9615` | `0.9623` | `0.0782` | `0.9431` | `0.9535` |
| **Selected (Option A)** | Validation (`35,069`) | `20` / `2,438` | `1.5772s` | `0.9528` | `0.9639` | `0.9669` | `0.9654` | `0.0772` | `0.9718` | `0.9781` |
| **Final (Full 175k Train)** | **Official Test (`82,332`)** | `20` / `3,027` | `2.8109s` | **`0.8698`** | **`0.8302`** | **`0.9599`** | **`0.8903`** | **`0.2405`** | **`0.8972`** | **`0.8657`** |

- **Baseline Confusion Matrix (Validation):** `TN = 10,324`, `FP = 876`, `FN = 920`, `TP = 22,949` (`results/baseline_confusion_matrix.png`).
- **Final Confusion Matrix (Official Test):** `TN = 28,100`, `FP = 8,900`, `FN = 1,819`, `TP = 43,513` (`results/final_confusion_matrix.png`).

---

## 11. Evaluation Metrics & Security Interpretation
Using **`Attack = 1`** as the positive class:
- **Attack Recall (`0.9599` test):** Out of `45,332` actual attacks, the Decision Tree caught `43,513` (`95.99%`) and missed `1,819`.
- **Precision (`0.8302` test):** Out of `52,413` alerts raised, `83.02%` were true attacks.
- **F1-score (`0.8903` test):** Harmonic balance between Precision and Recall.
- **False Positive Rate (`0.2405` test):** `8,900` of `37,000` Normal connections (`24.05%`) were misflagged as attacks (`FPR = FP / (FP + TN)`).
- **ROC-AUC (`0.8972`) & PR-AUC (`0.8657`):** Probability ranking performance across all thresholds (`results/final_roc_curve.png`, `results/final_pr_curve.png`, `results/final_classification_report.txt`).

---

## 12. RQ1 Findings — Model Performance & Trade-Offs
- **Validation vs. Official Test Shift:** While the Decision Tree stayed comfortably inside our pre-test `FPR <= 8%` target on validation (`7.72%` FPR, `96.69%` Recall, `0.9654` F1), official test `FPR` rose to **`24.05%`** even as Attack Recall remained very high (**`95.99%`**).
- **Why this occurred:** UNSW-NB15 exhibits a notable train-to-test shift—Normal traffic rises from `31.94%` in training to `44.94%` in testing, and test `state` introduces unseen values (`'ACC'`, `'CLO'`). Because the single tree learned hard threshold rules from an Attack-majority training set (`68.06%`), borderline test flows lean toward `Attack (1)`.
- **Security Trade-Off Takeaway:** The Decision Tree prioritizes high intrusion coverage (`95.99%` Recall) and ultra-fast training (`2.81s`), at the cost of higher false alarms on unseen test distributions. Integration-ready metrics are saved in [results/rq1_summary.csv](results/rq1_summary.csv).

---

## 13. RQ2 Findings — Feature Relevance
Feature relevance was measured two ways ([results/rq2_feature_importance.png](results/rq2_feature_importance.png)):
1. **Built-in Gini Importance (`final_dt_model.joblib`):** Sums impurity reductions across the 194 encoded features (`results/rq2_builtin_importance_top10.csv`).
2. **Permutation Importance (`n_repeats = 10`, Attack F1 on `X_val`):** Evaluates our 80%-trained Option A pipeline by shuffling each of the **42 original unencoded features** (`results/rq2_permutation_importance_top10.csv`).

| Rank | Built-in Gini Feature | Gini Score | Permutation Feature (Original 42) | Mean Val F1 Drop (± std) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `sttl` | `0.7167` | **`sttl`** *(Source Time-To-Live)* | `0.2264` ± `0.0016` |
| 2 | `ct_srv_dst` | `0.0646` | **`stcpb`** *(Source TCP base seq)* | `0.0904` ± `0.0008` |
| 3 | `sbytes` | `0.0473` | **`ct_dst_sport_ltm`** *(Dest+src port count)* | `0.0858` ± `0.0006` |
| 4 | `smean` | `0.0287` | **`sbytes`** *(Source bytes)* | `0.0805` ± `0.0008` |
| 5 | `ct_srv_src` | `0.0124` | **`smean`** *(Mean source packet size)* | `0.0348` ± `0.0008` |
| 6 | `ct_dst_src_ltm` | `0.0087` | **`ct_srv_dst`** *(Service+dest count)* | `0.0192` ± `0.0008` |
| 7 | `sinpkt` | `0.0079` | **`ct_srv_src`** *(Service+src count)* | `0.0162` ± `0.0006` |
| 8 | `tcprtt` | `0.0071` | **`dtcpb`** *(Dest TCP base seq)* | `0.0146` ± `0.0004` |
| 9 | `dload` | `0.0070` | **`sinpkt`** *(Source inter-packet time)* | `0.0123` ± `0.0004` |
| 10 | `state_CON` | `0.0068` | **`dinpkt`** *(Dest inter-packet time)* | `0.0117` ± `0.0005` |

- **Interpretation:** `sttl` is the dominant feature across EDA correlation (`+0.6927`), Gini (`71.67%`), and Permutation Importance (`-22.64%` F1 when shuffled). Built-in Gini concentrates heavily on top splits (`sttl`), whereas Permutation Importance highlights critical downstream TCP/connection-count features (`stcpb`, `ct_dst_sport_ltm`, `sbytes`, `smean`) needed for real F1 performance.

---

## 14. RQ3 Findings — Rare Attack Detection (Binary Model)
Using `attack_cat` strictly **after** binary prediction on [results/test_predictions.csv](results/test_predictions.csv), we computed $\text{Recall(category)} = \text{Detected} / \text{Total}$ across all 9 attack categories and compared against `class_weight="balanced"` ([results/rq3_category_recall.csv](results/rq3_category_recall.csv), [results/rq3_rare_attack_recall.png](results/rq3_rare_attack_recall.png)):

| Attack Category | Train Rows | Test Rows | Option A (`None`) Recall | `class_weight="balanced"` Recall | Diff |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Generic` | `40,000` | `18,871` | `0.9935` (`18,748/18,871`) | `0.9929` | `-0.0006` |
| `Exploits` | `33,393` | `11,132` | `0.9766` (`10,871/11,132`) | `0.9807` | `+0.0041` |
| **`Fuzzers`** | `18,184` | `6,062` | **`0.7862`** (`4,766/6,062`) | **`0.7517`** | `-0.0345` |
| `DoS` | `12,264` | `4,089` | `0.9897` (`4,047/4,089`) | `0.9917` | `+0.0020` |
| `Reconnaissance` | `10,491` | `3,496` | `0.9900` (`3,461/3,496`) | `0.9880` | `-0.0020` |
| `Analysis` *(rare)* | `2,000` | `677` | `0.9409` (`637/677`) | `0.9926` | `+0.0517` |
| `Backdoor` *(rare)* | `1,746` | `583` | `0.9931` (`579/583`) | `0.9931` | `0.0000` |
| `Shellcode` *(rare)* | `1,133` | `378` | `0.9550` (`361/378`) | `0.9497` | `-0.0053` |
| `Worms` *(rarest)* | `130` | `44` | `0.9773` (`43/44`) | `1.0000` (`44/44`) | `+0.0227` |

- **Key Finding:** Under binary classification, **rare categories were NOT missed**—even `Worms` (`130` train / `44` test) achieved **`97.73%`** recall and `Backdoor` achieved **`99.31%`**. Instead, **`Fuzzers`** (`18,184` train rows) was the hardest category (`78.62%` recall), accounting for **`1,296` of `1,819` (`71.2%`)** of all missed test attacks because fuzzing traffic overlaps closely with Normal traffic.
- **Class Weighting Effect:** `class_weight="balanced"` rebalances Normal vs. Attack overall rather than the 9 sub-categories—improving `Analysis` (`+5.17%`) and `Worms` (`100%`) while lowering `Fuzzers` (`-3.45%`) and `Shellcode` (`-0.53%`).

---

## 15. Interpretability
- **Top-3 Readable Tree Visualization:** Because the full `depth=20` tree has `3,027` leaves, [results/final_tree_top3.png](results/final_tree_top3.png) and [results/tree_top_rules.txt](results/tree_top_rules.txt) display the top 3 levels without altering the saved model. The root split is `sttl <= 61.00`; when `sttl <= 61.00` and `sinpkt > 0.00`, traffic is classified `Normal` in just 2 steps.
- **Traced Real Test Paths ([results/decision_paths_examples.txt](results/decision_paths_examples.txt)):**
  - *Rare `Worms` Attack (Test Row #387):* Detected in `14` explicit splits (`sttl = 254 > 61`, `sbytes = 1308 > 201`, `ct_srv_dst = 2`, `ct_dst_src_ltm = 1 <= 1.5`, ..., `sbytes > 831`) with `P(Attack) = 1.0000`.
  - *Normal Traffic (Test Row #1):* Classified as `Normal (0)` (`P(Attack) = 0.2500`) after `20` splits (`sttl = 254 > 61`, `sbytes = 1762`, `smean = 881`, `sload`, `ct_srv_src`).

---

## 16. Limitations
1. **Elevated Test False Positive Rate (`24.05%`):** Single-tree rectangular thresholds over-flagged Normal traffic on the shifted official test distribution compared to validation (`7.72%`).
2. **Model Variance & Path Depth:** Single Decision Trees are sensitive to training distribution shifts, and a `depth=20` tree (`3,027` leaves) still requires long paths (`14–20` rules) for borderline flows.
3. **`Fuzzers` Overlap:** `Fuzzers` remains difficult to separate from Normal traffic (`78.62%` recall).

---

## 17. Conclusion
We built, tuned, and evaluated a leak-free, reproducible **Decision Tree Classifier** on UNSW-NB15. Pre-pruning (`max_depth=20`) prevented the severe overfitting seen in the unrestricted baseline (`depth=40`, `4,793` leaves), achieving `0.9654` validation F1 and `7.72%` FPR. On the official test set (`82,332` rows), the final model trained in `2.81s` and achieved **`95.99%` Attack Recall**, **`0.8903` F1**, and **`0.8972` ROC-AUC**, while exposing a `24.05%` FPR under train-to-test shift. Across all analyses, `sttl`, `stcpb`, `ct_dst_sport_ltm`, `sbytes`, and `smean` drove detection, and binary recall stayed remarkably strong (`95.5%–99.3%`) even on rare attacks like `Worms` (`97.73%`), with `Fuzzers` representing the primary detection challenge.

---

## 18. References
1. Moustafa, N., & Slay, J. (2015). *UNSW-NB15: A comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set).* Military Communications and Information Systems Conference (MilCIS), IEEE.
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research (JMLR), 12, 2825–2830.
3. Team Master Project Execution Plan (December 2026): *Network Intrusion Detection — UNSW-NB15 (Binary Classification, Four Independent Model Workstreams).*
