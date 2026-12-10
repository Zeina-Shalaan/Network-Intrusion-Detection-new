# Random Forest for Network Intrusion Detection Using UNSW-NB15

**Individual Model Report — Person 4**

## 1. Introduction

This work investigates the effectiveness of the Random Forest algorithm in detecting malicious network traffic using the UNSW-NB15 dataset.

The task is formulated as binary classification, where network traffic is classified as either Normal (0) or Attack (1).

The main objective is to evaluate the model's detection performance, investigate false-positive behavior, identify important network traffic features, and examine its ability to detect different attack categories, particularly rare attacks.

## 2. Dataset Description and Exploration

The experiments use the official UNSW-NB15 training and testing datasets.

| Dataset | Records | Features |
|---|---:|---:|
| Training | 175,341 | 45 |
| Testing | 82,332 | 45 |

The target variable is `label`, where:
- 0 represents Normal traffic.
- 1 represents Attack traffic.

The `attack_cat` column is excluded from model inputs and retained separately for post-hoc attack-category analysis. The `id` column is also excluded because it is a sequential record identifier rather than a predictive network feature.

The training dataset contains:
- 56,000 Normal records (31.94%).
- 119,341 Attack records (68.06%).

The dataset contains nine attack categories in addition to Normal traffic. Their distributions are highly uneven, with categories such as Worms, Shellcode, Backdoor, and Analysis having relatively few samples.

## 3. Data Preprocessing

The preprocessing pipeline follows the shared project requirements.

### 3.1 Feature Selection

The following columns were excluded from the model inputs:
- `id`
- `attack_cat`
- `label`

The remaining 42 features were used for classification:
- 39 numerical features.
- 3 categorical features: `proto`, `service`, and `state`.

### 3.2 Data Inspection

The training dataset was checked for missing values, duplicate records, and infinite numerical values. No missing values, duplicates, or infinite numerical values were found.

### 3.3 Categorical Encoding

Categorical features were transformed using `OneHotEncoder` with `handle_unknown="ignore"`.

This allows the model to handle categories that appear in validation or testing data but were not encountered during training.

The encoder was fitted using training data only.

### 3.4 Numerical Features

Numerical features were passed through without scaling because Random Forest does not require feature scaling.

### 3.5 Training and Validation Split

The official training dataset was divided into:
- 80% training data: 140,272 records.
- 20% validation data: 35,069 records.

A stratified split with `random_state=42` was used to preserve the binary class distribution.

The official test dataset remained untouched during preprocessing decisions, hyperparameter experiments, and model selection.

## 4. Random Forest Methodology

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a final prediction.

Each tree is trained using randomized samples and feature subsets. The final classification is determined through majority voting.

The algorithm was selected because it can model nonlinear relationships, handle complex feature interactions, and provide built-in feature importance.

A preprocessing and classification pipeline was implemented using Scikit-learn. The fitted preprocessing object and classifier were saved together to support reproducibility.

## 5. Baseline Model and Hyperparameter Experiments

### 5.1 Baseline Configuration

The initial Random Forest model used:
- `n_estimators=100`
- `random_state=42`
- `n_jobs=-1`

The baseline achieved a validation F1-score of 97.06%.

### 5.2 Hyperparameter Experiments

Several experiments were conducted to investigate the effect of different Random Forest configurations.

**Number of estimators**

| Trees | Validation F1 | Training time |
|---:|---:|---:|
| 100 | 97.061% | 88.45 s |
| 200 | 97.085% | 185.02 s |
| 300 | 97.065% | 270.51 s |

Using 200 estimators produced the highest F1-score among these configurations.

**Maximum depth**

| Maximum depth | Validation F1 |
|---|---:|
| None | 97.085% |
| 10 | 95.729% |
| 20 | 96.955% |
| 30 | 97.074% |

The unrestricted depth configuration achieved the highest F1-score.

**Minimum samples per leaf**

| Minimum samples per leaf | Validation F1 |
|---:|---:|
| 1 | 97.085% |
| 2 | 97.069% |
| 4 | 96.895% |
| 8 | 96.709% |

Increasing the minimum leaf size generally improved attack recall and reduced training time, but resulted in lower F1-scores.

**Maximum features**

| Maximum features | Validation F1 | Training time |
|---|---:|---:|
| sqrt | 97.085% | 183.64 s |
| log2 | 97.062% | 167.33 s |
| None | 97.171% | 867.88 s |

Using all features produced a slightly higher F1-score, but required considerably more training time. The square-root configuration was selected as a more computationally efficient alternative.

### 5.3 Class Weighting Experiments

Two additional approaches were investigated.

**Balanced class weighting**

The `class_weight="balanced"` configuration was compared with the baseline.

The validation F1-score decreased slightly from 97.06% to 97.01%. The false-positive rate increased from approximately 7.67% to 7.82%.

This indicates that balanced weighting did not meaningfully improve overall performance.

**Category-based sample weighting**

Sample weights were calculated using the inverse frequency of attack categories in the training data. Normal records retained a weight of 1.

This experiment aimed to give relatively greater importance to less frequent attack categories.

However, the resulting validation F1-score decreased to approximately 96.98%, while the false-positive rate increased to approximately 7.97%.

Although Analysis recall improved, other categories such as Fuzzers and Shellcode experienced slight reductions.

Neither weighting approach provided a meaningful overall improvement over the baseline.

### 5.4 Selected Configuration

The selected configuration was:

| Parameter | Value |
|---|---|
| `n_estimators` | 200 |
| `max_depth` | None |
| `min_samples_leaf` | 1 |
| `max_features` | sqrt |
| `class_weight` | None |
| `random_state` | 42 |
| `n_jobs` | -1 |

The configuration was selected based on validation performance and computational efficiency.

## 6. RQ1 — Model Performance

**Research question:** How effectively does the Random Forest model distinguish normal network traffic from attacks while balancing detection performance and false alarms?

The final model was trained using the complete official training dataset and evaluated on the untouched official test dataset.

### 6.1 Official Test Results

| Metric | Result |
|---|---:|
| Accuracy | 87.09% |
| Precision | 81.71% |
| Attack Recall | 98.63% |
| F1-score | 89.38% |
| ROC-AUC | 97.90% |
| PR-AUC | 98.26% |
| False Positive Rate | 27.05% |

### 6.2 Confusion Matrix

| | Predicted Normal | Predicted Attack |
|---|---:|---:|
| Actual Normal | 26,991 | 10,009 |
| Actual Attack | 619 | 44,713 |

The model correctly detected 44,713 attack records and missed 619 attacks.

However, it incorrectly classified 10,009 normal records as attacks.

### 6.3 Interpretation

The model achieved a high attack recall of 98.63%, demonstrating its ability to identify most malicious traffic.

However, its precision was lower at 81.71%, and its false-positive rate reached 27.05%.

This means that although the model misses relatively few attacks, it generates a considerable number of false alarms.

The results reveal a trade-off between attack detection and false-positive behavior. In an intrusion detection environment, excessive false alarms can increase the workload of security analysts.

The validation F1-score was approximately 97.09%, compared with 89.38% on the official test dataset. This performance difference indicates a generalization gap that should be considered when interpreting the model's effectiveness.

## 7. RQ2 — Feature Relevance

**Research question:** Which network traffic features contribute most to Random Forest detection?

Two feature importance methods were used.

### 7.1 Built-in Feature Importance

Random Forest provides feature importance scores based on the contribution of features to the decision trees.

The top ten features were:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | ct_state_ttl | 0.099671 |
| 2 | dload | 0.083479 |
| 3 | sttl | 0.081303 |
| 4 | sload | 0.040736 |
| 5 | dttl | 0.037779 |
| 6 | ct_srv_dst | 0.036677 |
| 7 | dmean | 0.035928 |
| 8 | sbytes | 0.035852 |
| 9 | ackdat | 0.033430 |
| 10 | rate | 0.030038 |

The results indicate that traffic load, time-to-live values, and connection-related features contribute substantially to the model's predictions.

### 7.2 Permutation Importance

Permutation importance was calculated using the validation dataset, with attack-class F1-score as the scoring metric and five repetitions.

The top ten features were:

| Rank | Feature | Mean Importance |
|---:|---|---:|
| 1 | ct_srv_dst | 0.004278 |
| 2 | service | 0.004004 |
| 3 | ct_dst_src_ltm | 0.003143 |
| 4 | ct_srv_src | 0.002815 |
| 5 | sbytes | 0.002745 |
| 6 | dmean | 0.002364 |
| 7 | smean | 0.002050 |
| 8 | synack | 0.001688 |
| 9 | dttl | 0.001387 |
| 10 | ct_dst_ltm | 0.001379 |

The permutation importance results emphasize connection-count features and service information.

### 7.3 Interpretation

The two methods identify several important features, although their rankings differ.

Features such as `ct_srv_dst`, `sbytes`, `dmean`, and `dttl` appear among the important features across the two analyses.

This suggests that traffic characteristics and connection behavior provide useful information for distinguishing normal and malicious network traffic.

## 8. RQ3 — Rare Attack Detection

**Research question:** How effectively does the binary Random Forest model detect individual attack categories, particularly categories with fewer training samples?

The model predicts only Normal or Attack. The original `attack_cat` labels are used after prediction to calculate recall separately for each attack category.

### 8.1 Official Test Per-Category Recall

| Attack Category | Total Attacks | Detected | Missed | Recall |
|---|---:|---:|---:|---:|
| Fuzzers | 6,062 | 5,491 | 571 | 90.58% |
| Shellcode | 378 | 376 | 2 | 99.47% |
| Exploits | 11,132 | 11,090 | 42 | 99.62% |
| DoS | 4,089 | 4,086 | 3 | 99.93% |
| Reconnaissance | 3,496 | 3,495 | 1 | 99.97% |
| Analysis | 677 | 677 | 0 | 100% |
| Backdoor | 583 | 583 | 0 | 100% |
| Generic | 18,871 | 18,871 | 0 | 100% |
| Worms | 44 | 44 | 0 | 100% |

### 8.2 Interpretation

The results show that the model achieved high recall across most attack categories.

Fuzzers were the most difficult category to detect, with 571 missed records and a recall of 90.58%.

Exploits had 42 missed records, while Shellcode, DoS, and Reconnaissance had very few missed records.

Analysis, Backdoor, Generic, and Worms achieved 100% recall on the official test dataset.

However, the Worms category contains only 44 test records. Its perfect recall should therefore be interpreted cautiously because of its small sample size.

### 8.3 Effect of Class Weighting

Balanced class weighting did not produce meaningful improvements in rare-category detection.

This is expected because binary `class_weight="balanced"` balances Normal and Attack classes rather than the individual attack categories.

Category-based sample weighting slightly improved Analysis recall but did not consistently improve the other categories.

The baseline configuration was therefore retained.

## 9. Final Model and Reproducibility

The final Random Forest pipeline includes both the fitted preprocessing transformer and the trained classifier.

The following artifacts were saved:

- `random_forest_final.joblib`
- `final_model_configuration