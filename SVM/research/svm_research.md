# SVM research and experiment plan

## Objective
Build a binary Support Vector Machine classifier on UNSW-NB15 to distinguish Normal (`label=0`) from Attack (`label=1`) traffic.

## Experiments
1. LinearSVC baseline and C values: 0.01, 0.1, 1, 10.
2. Compare `class_weight=None` with `class_weight="balanced"`.
3. RBF SVC feasibility experiment with C and gamma variations on a stratified training subset.
4. Record validation accuracy, attack precision, attack recall, attack F1, ROC-AUC, average precision (PR-AUC proxy) and training time.
5. Select the final practical model using validation data only.

## Why scale?
SVM optimization and RBF distances are sensitive to feature scales. Numerical features are standardized in a preprocessing pipeline. Categorical features (`proto`, `service`, `state`) are imputed and one-hot encoded.

## Interpretation cautions
- `LinearSVC` and `SVC` expose decision scores through `decision_function`; these are not calibrated probabilities.
- `average_precision_score` is reported as Average Precision, a commonly used summary of the precision-recall curve. Label it accurately in the report.
- RBF is computationally expensive. The provided RBF experiment uses a subset and is reported separately from full-data LinearSVC experiments.
- Permutation importance is calculated on the validation split, not the official test set.

## Dataset observations
The supplied training file has 175,341 records and 45 columns; the supplied official test file has 82,332 records and 45 columns. Both have the same column names. The training binary label counts are 56,000 Normal and 119,341 Attack. The official test binary label counts are 37,000 Normal and 45,332 Attack. These are descriptive dataset counts, not model results.

## References
- UNSW Canberra, UNSW-NB15 dataset: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- scikit-learn SVM user guide: https://scikit-learn.org/stable/modules/svm.html
- scikit-learn Pipeline documentation: https://scikit-learn.org/stable/modules/compose.html#pipeline
