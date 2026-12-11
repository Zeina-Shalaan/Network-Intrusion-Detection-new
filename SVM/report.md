# Individual Report — Person 3: Support Vector Machine

## 1. Objective

The objective of this part of the project is to develop a Support Vector Machine (SVM) model to classify network traffic records from the UNSW-NB15 dataset into two classes:

- Normal (`label = 0`)
- Attack (`label = 1`)

The experiments compare LinearSVC and an RBF-kernel SVM. Different values of the regularization parameter C and class-weighting strategies are evaluated. The final model is selected using validation data and evaluated on the official test dataset.

## 2. Dataset

The UNSW-NB15 dataset contains network traffic records used for intrusion detection.

The dataset consists of:

- Official training CSV: 175,341 rows and 45 columns.
- Official testing CSV: 82,332 rows and 45 columns.
- Target variable: `label`.
- Attack category column: `attack_cat`.

The target variable represents two classes:

- `0`: Normal traffic.
- `1`: Attack traffic.

The training dataset contains:

| Class | Number of records | Percentage |
|---|---:|---:|
| Normal (0) | 56,000 | 31.94% |
| Attack (1) | 119,341 | 68.06% |
| Total | 175,341 | 100% |

The columns `id` and `attack_cat` were excluded from the model inputs. The target column `label` was also excluded from the input features because it is the value being predicted.

The `attack_cat` column was retained separately for analysis after prediction, allowing the model's recall to be evaluated for individual attack categories without exposing category information to the model.

## 3. Exploratory Data Analysis

Exploratory data analysis was performed using `notebooks/eda.ipynb` and the official training dataset.

The dataset contains numerical and categorical features.

Examples of numerical features include:

- `dur`: Connection duration.
- `spkts`: Source-to-destination packet information.
- `sbytes`: Source-to-destination bytes.
- `dbytes`: Destination-to-source bytes.
- `sttl` and `dttl`: Time-to-live values.
- `rate`: Connection rate.

The categorical features include:

- `proto`: Network protocol.
- `service`: Network service.
- `state`: Connection state.

The training dataset contains 42 numerical columns, 3 categorical columns, and the remaining identifier, target and attack-category columns.

The EDA results showed:

- No missing values were detected in the training dataset.
- No duplicate rows were detected.
- The target distribution is imbalanced, with 119,341 attack records and 56,000 normal records.
- Numerical features have different scales and ranges.
- Some numerical features have highly dispersed values and large differences between their means and medians.

The attack-category distribution in the training dataset was:

| Attack category | Number of records |
|---|---:|
| Generic | 40,000 |
| Exploits | 33,393 |
| Fuzzers | 18,184 |
| DoS | 12,264 |
| Reconnaissance | 10,491 |
| Analysis | 2,000 |
| Backdoor | 1,746 |
| Shellcode | 1,133 |
| Worms | 130 |

The category distribution shows that some attack types, particularly Worms and Shellcode, have considerably fewer training examples than categories such as Generic and Exploits.

These observations motivated the evaluation of class weighting and per-category attack recall.

## 4. Preprocessing

The official training dataset was divided into training and validation subsets using a stratified 80/20 split.

The resulting datasets were:

| Dataset | Number of records | Number of input features |
|---|---:|---:|
| Training split | 140,272 | 42 |
| Validation split | 35,069 | 42 |

The split preserved the original class proportions.

The training split contained:

- Normal: 44,800 records.
- Attack: 95,472 records.

The validation split contained:

- Normal: 11,200 records.
- Attack: 23,869 records.

The preprocessing pipeline applied different transformations to numerical and categorical features.

**Numerical features:**

- Missing values were handled using median imputation.
- StandardScaler was used to standardize numerical features.

**Categorical features:**

- Missing values were handled using most-frequent imputation.
- One-hot encoding was applied to convert categorical values into numerical features.

The preprocessing transformations were fitted using training data only and then applied to validation or test data. This prevents information from the validation and test datasets from influencing preprocessing during training.

The final input contained 42 original features before one-hot encoding.

## 5. SVM Experiments

### 5.1 LinearSVC Experiments

LinearSVC was evaluated using four values of the regularization parameter C:

- 0.01
- 0.1
- 1
- 10

Two class-weighting strategies were tested:

- `None`: Uses the default class weighting.
- `balanced`: Automatically adjusts class weights according to class frequencies.

All LinearSVC experiments used the complete training split of 140,272 records and were evaluated on the validation split of 35,069 records.

The results were:

| C | Class weight | Accuracy | Attack precision | Attack recall | Attack F1 |
|---:|---|---:|---:|---:|---:|
| 0.01 | None | 93.55% | 91.87% | 99.32% | 95.45% |
| 0.1 | None | 93.61% | 91.99% | 99.25% | 95.48% |
| 1 | None | 93.65% | 92.05% | 99.25% | 95.51% |
| 10 | None | 93.67% | 92.06% | 99.26% | 95.52% |
| 0.01 | balanced | 93.09% | 94.21% | 95.73% | 94.96% |
| 0.1 | balanced | 93.22% | 94.55% | 95.55% | 95.05% |
| 1 | balanced | 93.22% | 94.63% | 95.46% | 95.04% |
| 10 | balanced | 93.26% | 94.68% | 95.45% | 95.07% |

The default class-weighting experiments achieved higher attack recall and attack F1 than the balanced experiments in this validation comparison.

The highest validation attack F1 was obtained by LinearSVC with C = 10 and class_weight = None.

### 5.2 RBF Feasibility Experiments

An RBF-kernel SVM was also tested to investigate whether a nonlinear kernel could provide useful classification performance.

Because RBF training is more computationally expensive, the experiments used:

- Training subset: 5,000 records.
- Validation subset: 5,000 records.
- Class weight: balanced.
- C values: 0.1, 1 and 10.
- Gamma values: scale, 0.01 and 0.1.

The results were:

| C | Gamma | Accuracy | Attack precision | Attack recall | Attack F1 |
|---:|---|---:|---:|---:|---:|
| 0.1 | scale | 92.38% | 91.65% | 97.71% | 94.58% |
| 0.1 | 0.01 | 91.68% | 90.35% | 98.27% | 94.14% |
| 0.1 | 0.1 | 92.50% | 92.87% | 96.39% | 94.59% |
| 1 | scale | 92.84% | 93.46% | 96.21% | 94.82% |
| 1 | 0.01 | 93.38% | 92.11% | 98.74% | 95.31% |
| 1 | 0.1 | 91.96% | 93.94% | 94.27% | 94.10% |
| 10 | scale | 92.14% | 94.90% | 93.48% | 94.18% |
| 10 | 0.01 | 92.70% | 94.16% | 95.18% | 94.67% |
| 10 | 0.1 | 92.54% | 94.93% | 94.06% | 94.49% |

The best RBF attack F1 in these experiments was approximately 95.31%, obtained with C = 1 and gamma = 0.01.

These experiments were performed on smaller subsets than the LinearSVC experiments. Therefore, their results are feasibility diagnostics and are not directly comparable with the full-training-split LinearSVC results.

### 5.3 Model Selection

The final model was selected using validation data only.

The selection rule was:

1. Choose the LinearSVC configuration with the highest validation attack F1.
2. If there is a tie, use average precision as the first tie-breaker.
3. If there is still a tie, use attack recall.

Only the full-training-split LinearSVC experiments were eligible for final selection. The RBF subset experiments were excluded from automatic model selection.

The selected configuration was:

| Parameter | Selected value |
|---|---|
| Model | LinearSVC |
| Kernel | Linear |
| C | 10 |
| Class weight | None |
| Validation attack F1 | 95.52% |
| Validation average precision | 99.15% |
| Validation attack recall | 99.26% |

This configuration was then refitted using the complete official training dataset before evaluation on the official test dataset.

## 6. Official Test Evaluation

After selecting the model using validation data, the final LinearSVC pipeline was trained using the complete official training dataset and evaluated on the separate official test dataset containing 82,332 records.

The official test results were:

| Metric | Result |
|---|---:|
| Accuracy | 81.28% |
| Attack precision | 75.16% |
| Attack recall | 98.57% |
| Attack F1-score | 85.29% |
| ROC-AUC | 95.42% |
| Average precision (PR-AUC) | 96.46% |
| False positive rate | 39.91% |

The confusion matrix was:

| | Predicted Normal | Predicted Attack |
|---|---:|---:|
| Actual Normal | 22,233 | 14,767 |
| Actual Attack | 646 | 44,686 |

The confusion matrix values were:

- True negatives (TN): 22,233.
- False positives (FP): 14,767.
- False negatives (FN): 646.
- True positives (TP): 44,686.

The final model achieved a high attack recall of 98.57%, meaning that it detected most of the actual attack records.

However, attack precision was 75.16%, and the false positive rate was 39.91%. This indicates that a considerable number of normal records were incorrectly classified as attacks.

The final model training measurements were:

- Training wall-clock time: 27.64 seconds.
- CPU time: 26.47 seconds.
- Peak sampled process memory: 536.32 MB.

The fitted preprocessing and classification pipeline was saved as:

`saved_model/svm_final_pipeline.joblib`

The official test metrics were saved in:

`results/metrics/official_test_metrics.json`

The official test dataset was used only after model selection and final model fitting.

## 7. RQ2 — Feature Importance

Permutation importance was used to identify which input features contributed most to the model's attack-class F1 score.

The analysis was performed on validation data using attack-class F1 as the scoring metric.

Five permutation repeats were used.

The top ten features were:

| Rank | Feature | Mean importance |
|---:|---|---:|
| 1 | proto | 0.182087 |
| 2 | dttl | 0.142118 |
| 3 | state | 0.096870 |
| 4 | dload | 0.082970 |
| 5 | service | 0.049387 |
| 6 | ct_srv_dst | 0.048375 |
| 7 | sttl | 0.020283 |
| 8 | dloss | 0.018567 |
| 9 | dmean | 0.016223 |
| 10 | dwin | 0.016095 |

The three highest-ranking features were `proto`, `dttl` and `state`.

Permutation importance measures the decrease in model performance when a feature is randomly shuffled. A larger importance value indicates that shuffling the feature caused a larger reduction in attack F1.

These results indicate that protocol, destination time-to-live and connection state were particularly influential features for this fitted model.

The results were saved in:

`results/metrics/permutation_importance.csv`

## 8. RQ3 — Rare Attack Detection

The final model was evaluated separately for each attack category using the official test predictions.

The results were:

| Attack category | Test records | Detected attacks | Missed attacks | Recall |
|---|---:|---:|---:|---:|
| Worms | 44 | 44 | 0 | 100.00% |
| Shellcode | 378 | 377 | 1 | 99.74% |
| Backdoor | 583 | 581 | 2 | 99.66% |
| Analysis | 677 | 637 | 40 | 94.09% |
| Reconnaissance | 3,496 | 3,488 | 8 | 99.77% |
| DoS | 4,089 | 4,050 | 39 | 99.05% |
| Fuzzers | 6,062 | 5,763 | 299 | 95.07% |
| Exploits | 11,132 | 10,903 | 229 | 97.94% |
| Generic | 18,871 | 18,843 | 28 | 99.85% |

The model achieved its highest recall for Worms, with all 44 test records detected. However, this category has a small number of test examples.

The lowest recall was recorded for Analysis at 94.09%, followed by Fuzzers at 95.07%.

Although the model achieved high recall for most categories, the results show that detection performance differs between attack types.

The Analysis and Fuzzers categories had more missed attack records than several other categories.

The results were saved in:

`results/metrics/per_category_recall.csv`

## 9. Computational Cost and Limitations

The computational cost of the experiments was measured using:

- Training wall-clock time.
- Process CPU time.
- Peak sampled process RSS memory.

The measurements depend on the computer hardware, operating system and background processes. Peak RSS was sampled periodically and may not capture very brief memory spikes.

### 9.1 LinearSVC Computational Cost

The LinearSVC experiments used 140,272 training records and 35,069 validation records.

| C | Class weight | Wall time (seconds) | CPU time (seconds) | Peak RSS (MB) |
|---:|---|---:|---:|---:|
| 0.01 | None | 7.64 | 6.05 | 441.13 |
| 0.1 | None | 11.66 | 11.45 | 442.74 |
| 1 | None | 10.77 | 10.78 | 424.24 |
| 10 | None | 30.97 | 30.81 | 433.70 |
| 0.01 | balanced | 6.94 | 6.95 | 441.37 |
| 0.1 | balanced | 9.67 | 9.53 | 435.55 |
| 1 | balanced | 14.00 | 14.00 | 432.35 |
| 10 | balanced | 30.96 | 30.78 | 362.06 |

The results show that training time varied with C and class weighting. The C = 10 experiments took approximately 31 seconds, while the fastest LinearSVC experiment took approximately 6.94 seconds.

### 9.2 RBF Computational Cost

The RBF experiments used 5,000 training records and 5,000 validation records.

| C | Gamma | Wall time (seconds) | CPU time (seconds) | Peak RSS (MB) |
|---:|---|---:|---:|---:|
| 0.1 | scale | 1.12 | 1.09 | 168.96 |
| 0.1 | 0.01 | 1.24 | 1.25 | 173.86 |
| 0.1 | 0.1 | 1.08 | 1.05 | 169.86 |
| 1 | scale | 0.76 | 0.75 | 159.62 |
| 1 | 0.01 | 0.81 | 0.81 | 160.98 |
| 1 | 0.1 | 0.79 | 0.78 | 160.95 |
| 10 | scale | 0.63 | 0.66 | 155.68 |
| 10 | 0.01 | 0.66 | 0.66 | 156.82 |
| 10 | 0.1 | 0.67 | 0.69 | 158.14 |

The RBF experiments used much smaller subsets than the LinearSVC experiments. Their lower measured training times and memory usage should therefore not be interpreted as proof that RBF is inherently more computationally efficient.

### 9.3 Final Model Training Cost

The final model was refitted using the complete official training dataset.

Its measured computational cost was:

| Measurement | Result |
|---|---:|
| Training wall-clock time | 27.64 seconds |
| CPU time | 26.47 seconds |
| Peak sampled process RSS | 536.32 MB |

Three computational-cost plots were also generated:

- `results/plots/training_time_comparison.png`
- `results/plots/training_cpu_comparison.png`
- `results/plots/training_memory_comparison.png`

These plots compare the measured costs of the different experiments.

## 10. Class-Weighting Comparison by Attack Category

A separate comparison was performed to investigate the effect of class weighting on the recall of individual attack categories.

Two LinearSVC models were trained using the selected value C = 10:

- `class_weight = None`
- `class_weight = balanced`

Both models used the same training and validation splits. The comparison was performed on validation data only.

The category-level validation recall results were:

| Attack category | None recall | Balanced recall |
|---|---:|---:|
| Analysis | 99.76% | 96.68% |
| Backdoor | 99.36% | 97.13% |
| DoS | 99.52% | 98.39% |
| Exploits | 99.51% | 98.04% |
| Fuzzers | 96.68% | 77.38% |
| Generic | 99.98% | 99.85% |
| Reconnaissance | 99.77% | 98.22% |
| Shellcode | 99.56% | 94.67% |
| Worms | 100.00% | 100.00% |

The default class-weighting model achieved higher recall in eight out of the nine attack categories. Both models achieved the same recall for Worms.

The largest difference occurred in the Fuzzers category. The default model achieved 96.68% recall, while the balanced model achieved 77.38%.

The results show that balanced class weighting did not improve attack recall in this validation experiment.

This may be related to the fact that the dataset contains more Attack records than Normal records. Balanced weighting increases the importance of the less frequent Normal class and changes the model's decision boundary.

However, class weighting can affect different evaluation metrics differently, so recall should not be considered the only measure of model performance.

This comparison was performed using validation data only. The official test results were not used to select or retune the class-weighting configuration.

The results were saved in:

`results/metrics/class_weight_category_comparison.csv`

## 11. Conclusion

The SVM experiments investigated both LinearSVC and RBF-kernel SVM models for binary network intrusion detection using the UNSW-NB15 dataset.

Among the full-training-split LinearSVC experiments, the selected configuration was LinearSVC with C = 10 and class_weight = None. It achieved a validation attack F1-score of 95.52%.

On the official test dataset, the final model achieved:

- 81.28% accuracy.
- 75.16% attack precision.
- 98.57% attack recall.
- 85.29% attack F1-score.
- 95.42% ROC-AUC.
- 96.46% average precision.

The high attack recall indicates that the model detected most attack records. However, the false positive rate of 39.91% shows that a substantial number of normal records were incorrectly classified as attacks.

Permutation importance identified `proto`, `dttl` and `state` as the three most influential features according to validation attack F1.

The per-category evaluation showed high recall for most attack categories, while Analysis and Fuzzers had the lowest recall among the evaluated categories.

The class-weighting comparison showed that the default weighting strategy achieved higher validation recall in eight out of nine attack categories compared with balanced weighting.

Finally, computational-cost measurements showed that training time and memory usage varied across configurations. The RBF experiments were performed on smaller subsets and therefore cannot be directly compared with the full-data LinearSVC experiments.

Overall, LinearSVC with C = 10 and default class weighting provided the selected final model for this experiment. Its high attack recall is promising for detecting malicious traffic, although the false positive rate remains an important limitation that should be considered in practical intrusion detection systems.