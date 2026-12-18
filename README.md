# Network Intrusion Detection Using Machine Learning (UNSW-NB15)

This project evaluates how well four supervised machine learning classifiers detect malicious network traffic on the **UNSW-NB15** dataset. Rather than ranking models by accuracy alone, we examine the practical security trade-off between catching attacks, keeping false alarms manageable, understanding which traffic features matter most, and detecting rare attack types.

## Project Goals

1. Explore and preprocess the official UNSW-NB15 dataset while avoiding data leakage.
2. Build and tune four independent binary intrusion detection models.
3. Compare all four models fairly on the same untouched official test set.
4. Answer three shared security research questions covering detection performance (RQ1), feature relevance (RQ2), and rare attack detection (RQ3).

## Dataset (UNSW-NB15)

We use the official pre-split UNSW-NB15 CSV files (`175,341` training rows and `82,332` official test rows):

- **Task:** Binary classification (`label`: `0` = Normal, `1` = Attack, with Attack as the positive class).
- **Input features (42):** 39 numerical and 3 categorical features (`proto`, `service`, `state`).
- **Excluded from model inputs:** `id` (sequential row identifier) and `attack_cat` (9 attack sub-categories: `Analysis`, `Backdoor`, `DoS`, `Exploits`, `Fuzzers`, `Generic`, `Reconnaissance`, `Shellcode`, `Worms`), kept separate for post-prediction RQ3 analysis.

### Central `data/` Folder & Download Instructions

Because the raw files total ~45.5 MB, they are excluded from Git via `.gitignore`. To run the scripts locally:

1. Download the official pre-split UNSW-NB15 CSVs (`UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`) from the UNSW Canberra Cyber dataset page (or its official Kaggle mirror).
2. Place both files inside `data/raw/`.

## Team & Independent Model Ownership

Each member owned one complete end-to-end workstream — including independent EDA, preprocessing, hyperparameter tuning on an 80/20 training/validation split, one-time official test evaluation, and an individual summary README:

- **Mira Micheal:** Logistic Regression (`Logistic_Reg/LR_readme.md`)
- **Maya Shalash:** Decision Tree (`decision Tree/DT_readme.md`)
- **Mennatallah Fouad:** Support Vector Machine (`SVM/SVM_readme.md`)
- **Zeina Shalaan:** Random Forest (`Random forest/RF_readme.md`)

## Folder Guide

```text
Network-Intrusion-Detection-new/
├── data/
│   ├── raw/                  # Official UNSW-NB15 training & testing CSVs (gitignored)
│   └── README.md             # Dataset details and download instructions
├── Logistic_Reg/             # Mira Micheal — LR (src/, results/, saved_model/, data/analysis/, LR_readme.md)
├── decision Tree/            # Maya Shalash — DT (src/, results/, saved_model/, data/processed/, experiments/, research/, DT_readme.md)
├── SVM/                      # Mennatallah Fouad — SVM (src/, results/, saved_model/, experiments/, SVM_readme.md)
├── Random forest/            # Zeina Shalaan — RF (src/, results/, saved_model/, Report/, RF_readme.md)
├── comparison/               # Integrated RQ1–RQ3 scripts, CSVs, and comparison_plots/
├── requirements.txt          # Pinned Python dependencies
├── .gitignore
└── README.md
```

Each model writes its own metrics, predictions, and plots into its `results/` folder.

## Accessing Comparison Results & Analysis

All integrated outputs live in `comparison/`:

1. **RQ1 metrics table:** `comparison/comparison_table.csv`
2. **RQ2 feature relevance (Top-10 Attack-F1 permutation importance):** `comparison/permutation_importance.csv`
3. **RQ3 rare-attack recall (all 9 categories):** `comparison/category_recall.csv`
4. **Comparison figures:** `comparison/comparison_plots/`
   - `rq1_metrics_comparison.png`
   - `rq1_detection_vs_fpr_tradeoff.png`
   - `rq1_roc_and_pr_curves.png`
   - `rq2_top10_permutation_importance.png`
   - `rq3_rare_attack_category_recall.png`

## Environment Setup

- **Python version:** Python `3.11.9`
- **Main libraries:** `scikit-learn==1.9.1`, `pandas==3.1.2`, `numpy==2.4.6`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `joblib==1.6.0`, `scipy==1.17.1`, `psutil==7.2.2`

Create a virtual environment and install the pinned dependencies from the project root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Running the Project

### 1. Reproducing the Main Cross-Model Comparison (Single Command)

Once the raw UNSW-NB15 CSVs are in `data/raw/` and the individual models' official test predictions are present, this single command runs all comparability `assert` checks (row counts, label/category alignment, metric verification) and reproduces `comparison/comparison_table.csv`, `comparison/permutation_importance.csv`, `comparison/category_recall.csv`, and all PNG figures in `comparison/comparison_plots/`:

```bash
python comparison/build_comparison.py
```

### 2. Running Each Independent Model Workstream (Execution Order)

Each workstream can be reproduced independently from the repository root (or inside its own folder):

- **Logistic Regression (`Logistic_Reg/`):**
  ```bash
  python Logistic_Reg/src/eda.py
  python Logistic_Reg/src/train.py
  python Logistic_Reg/src/evaluate.py
  # Full-training-set (175,341 rows, default 0.5 threshold) workflow used in the team comparison:
  python Logistic_Reg/src/logistic_regression_full_train.py
  ```
- **Decision Tree (`decision Tree/`):**
  ```bash
  cd "decision Tree"
  python src/eda.py
  python src/preprocessing.py
  python src/train.py
  python src/evaluate.py
  cd ..
  ```
- **SVM (`SVM/`):**
  ```bash
  python SVM/src/eda.py
  python SVM/src/preprocessing.py
  python SVM/src/train.py
  python SVM/src/evaluate.py
  python SVM/src/analyze.py
  python SVM/src/permutation_importance.py
  python SVM/src/class_weight_category_comparison.py
  python SVM/src/plot_training_cost.py
  ```
- **Random Forest (`Random forest/`):**
  ```bash
  python "Random forest/src/eda.py"
  python "Random forest/src/train.py"
  python "Random forest/src/evaluate.py"
  # Full hyperparameter, class-weight, and threshold exploration:
  python "Random forest/src/random_forest_experiments.py"
  python "Random forest/Report/make_figures.py"
  ```

## Project Limitations

- **Train-to-test distribution shift:** Attack traffic drops from `68.06%` in training to `55.06%` in the official test set, and normal traffic in the test set is harder to separate — causing validation scores to appear noticeably higher than official test scores across all four models.
- **Rare-category sample size:** The rarest attack type (`Worms`) has only `130` training rows and `44` official test rows, so its recall carries wider sampling uncertainty.
- **Testbed artifacts:** High reliance on TTL-related fields (`sttl`, `dttl`) reflects UNSW-NB15 lab routing characteristics and may not generalize directly to production enterprise networks.
- **SVM kernel scaling:** Because RBF-kernel SVM scales poorly on `140,272+` rows, RBF experiments were run only on a `5,000`-row stratified feasibility subset and excluded from final selection. The final evaluated SVM (`LinearSVC`) was trained on all `175,341` rows.
- **Minor cross-model experimental notes:** Decision Tree used `n_repeats=10` (and stratified its 80/20 split on `attack_cat`) for permutation importance, while the other three models used `n_repeats=5` (stratified on `label`). For Logistic Regression, the team comparison uses the full-train `0.5`-threshold outputs to match DT, SVM, and RF, and evaluates the saved 80%-split LR model with Attack-F1 permutation importance inside comparison to match all the 4 models


## AI Use

In accordance with course policy, our  final report  presentation are authored entirely by the team without generative AI.Generative AI assistance was used only for repository integration, script conversion, and comparison plotting as listed below:

During the development of this project, we used different AI-assisted tools to support our work. Google Antigravity (Gemini) was used to help integrate project files, converting notebooks to python(.py) files, including preparing comparison script, updating paths, and organizing project documentation. ChatGPT was used to understand technical concepts, discuss coding approaches, review code, and troubleshoot implementation issues. Claude was used to provide coding assistance, explain technical concepts, and support different development tasks. We used these tools mainly to save time, improve our understanding, and help solve technical problems throughout the project. The team remained responsible for the implementation, experimental decisions, verification of results, and final conclusions.
