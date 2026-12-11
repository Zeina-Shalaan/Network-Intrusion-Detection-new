# Person 3 — Support Vector Machine (SVM)
**Project:** Network Intrusion Detection using UNSW-NB15  
**Task:** Binary classification (`label`: 0 = Normal, 1 = Attack)

This folder is prepared for the Person 3 SVM workstream. It includes the dataset files supplied for this project, reproducible scripts, an EDA notebook, experiment logs, result folders and a report template.

## Dataset supplied
- `data/UNSW_NB15_training-set.csv` — 175,341 rows, 45 columns
- `data/UNSW_NB15_testing-set.csv` — 82,332 rows, 45 columns
- `data/NUSW-NB15_features.csv` — feature description file supplied with the dataset

The training and testing CSVs have matching columns. The target column is `label`; `attack_cat` is retained for post-prediction category analysis only.

## Setup
Run commands from this `person_3_svm` directory.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

## Run in this order
```bash
python src/preprocessing.py
jupyter notebook
```
Open `notebooks/eda.ipynb` and run the cells. Then:
```bash
python src/train.py
python src/plot_training_cost.py
python src/class_weight_category_comparison.py
python src/permutation_importance.py
python src/evaluate.py
python src/analyze.py
```

`train.py` creates validation experiment results and writes the selected **full-training-split LinearSVC** configuration to `results/metrics/best_model_config.json`. It also runs a small RBF feasibility experiment. RBF subset results are diagnostic and are not automatically selected for the final official-test model.

## Data-leakage rules
- The official testing CSV is not used by EDA, preprocessing fitting, hyperparameter tuning or model selection.
- All imputers, encoders and scalers are fitted inside a pipeline on training rows only.
- `id` and `attack_cat` are excluded from model inputs.
- `label` is the only prediction target.
- `attack_cat` is joined to predictions only after final prediction, for per-category attack recall.
- Do not adjust model choices after viewing official test results.

## GitHub note
The supplied CSV files are included in this folder. Each is below GitHub's 100 MB individual-file limit, but GitHub may warn about files larger than 50 MB (these files are smaller). If your team has a data-handling policy that prohibits committing datasets, remove the CSVs from Git tracking and retain the instructions in `data/README.md`.

## Outputs
Generated metrics go to `results/metrics/`, plots to `results/plots/`, predictions to `results/predictions/`, and the fitted pipeline to `saved_model/`. Generated results are not pre-filled: run the scripts to create real measured outputs.


## Additional analyses added
- `src/train.py` records training wall time, process CPU time, and sampled peak process RSS memory for each experiment in `results/metrics/svm_comparison.csv`.
- `src/plot_training_cost.py` creates wall-time, CPU-time, and memory comparison plots in `results/plots/`.
- `src/class_weight_category_comparison.py` trains `LinearSVC` with `class_weight=None` and `class_weight="balanced"` using the selected validation-split C value, then compares recall for each attack category on the validation split. This is validation-only diagnostic analysis; it does not use the official test set and must not be used to retune the model after final test evaluation.
- The memory value is sampled process RSS, so very brief memory spikes may be missed. CPU time is process CPU time, and measurements depend on the computer and background activity.

If upgrading an existing copy, install the added dependency and rerun `python src/train.py` before making the plots:
```bash
python -m pip install -r requirements.txt
python src/train.py
python src/plot_training_cost.py
python src/class_weight_category_comparison.py
```
