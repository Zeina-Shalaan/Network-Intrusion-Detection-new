# LR Survival Guide — Logistic_Reg (final full-train model, threshold 0.5)

Project: UNSW-NB15 network intrusion detection, binary classification with Logistic Regression.
Task: given one network connection (a row), predict label = 1 (Attack) or 0 (Normal).
attack_cat (DoS, Worms…) is NEVER fed to the model — only used afterwards to check which attack types get missed.

**What's new in this version:** the FINAL model is retrained on the **full training set (175,341 rows)** and reported at the **default 0.5 threshold** — the same threshold all four team models use in the comparison. The validation-tuned 0.3 threshold is now a secondary *threshold study*, not the headline.

---

## PART 0 — THE ONE PARAGRAPH THAT MATTERS

We scale numeric features and one-hot encode proto/service/state inside a scikit-learn Pipeline, so preprocessing is fit only on training data. We split the official training file 80/20 (stratified, seed 42), run a grid of 24 models (C × penalty × class_weight), and pick the winner by validation PR-AUC → **C=100, L2, class_weight=balanced**. We then **retrain that configuration on the full 175,341-row training set** and evaluate it once on the official test set at **threshold 0.5**: catches **93.3% of attacks**, false-alarm rate **27.6%**, precision **80.6%**, F1 **0.865**, accuracy **0.839**, PR-AUC **0.968**, trained in **28.7 s**. Weakest category: **Fuzzers 70.0%**. Threshold study: a validation-tuned 0.3 lifts recall to 97.8% but FPR to 38.6% and F1 drops to 0.853.

---

## PART 1 — THE CODE, FILE BY FILE

### logistic_regression_full_train.py — THE FINAL RUN

Does everything for the final model in one script:

1. Load training file (175,341 rows). Drop `id`, `attack_cat`, `label` from inputs.
2. 80/20 stratified split (seed 42) — for SELECTION only.
3. Pipeline = ColumnTransformer(StandardScaler on 39 numeric, OneHotEncoder(handle_unknown="ignore") on proto/service/state) → LogisticRegression(liblinear, max_iter=2000).
4. Baseline (C=1, L2, no weighting) on validation + per-category recall.
5. 24-model grid, ranked by validation PR-AUC → `logistic_regression_experiments.csv`, `lr_c_sweep.png`.
6. Class-weighting experiment: best config with default vs balanced, overall + per category.
7. Coefficients + permutation importance of the selected config fit on the 80% split (validation, raw columns, PR-AUC drop) → csv + png.
8. **Final fit on the FULL training set (X, y)** → evaluate on the official test set at 0.5.
9. Threshold trade-off 0.3–0.9 on test (reported for discussion, NOT used to choose).
10. Per-category recall on test; saves `logistic_regression_final.joblib`, all `lr_final_*` files, config JSON; reloads the model to check it predicts.

### preprocessing.py / train.py / evaluate.py — THE THRESHOLD STUDY

Same preprocessing and same grid, but the model stays trained on the 80% split, and train.py **tunes the threshold on validation** (max F1 over 0.1–0.9 → 0.3 for balanced, 0.5 for default). evaluate.py is the only file in that path that touches test and applies the validation-chosen threshold. Outputs: `metrics.json`, `threshold_tuning_validation.csv`, `threshold_tradeoff.csv`, `per_category_recall.csv`, plots.

### Preprocessing — what to say

- **StandardScaler** on numeric: LR computes a weighted SUM; unscaled huge-range columns (bytes in millions) dominate, regularisation hits features unevenly, solver converges badly.
- **OneHotEncoder** on proto/service/state: each category becomes a 0/1 column (proto_tcp, state_RST…); `handle_unknown="ignore"` → unseen test categories become all-zero rows.
- **THE GOLDEN RULE**: preprocessing is fit only on training data — guaranteed because it sits inside the Pipeline. Fitting on test = leakage → inflated, dishonest scores.
  - "Does that cause overfitting?" → It causes leakage, a cousin of overfitting: same symptom (optimistic scores), different mechanism (contaminated evaluation).

**Hyperparameters (define these cold):**
- **C = inverse regularisation strength.** Small C = strong = simpler; large C = weak. C=100 won — with 140k rows underfitting was the bigger risk.
- **L1 vs L2:** L1 = Lasso, can zero out coefficients (192→63 non-zero at C=1); L2 = Ridge, shrinks all. L2 won: same score, ~5× faster.
- **class_weight=balanced:** weights classes inversely to frequency. Attacks are the MAJORITY (68%), so balanced DOWN-weights attacks → fewer false alarms at 0.5.
- **solver=liblinear:** supports L1 and L2 for binary; max_iter=2000; seed 42.

---

## PART 2 — THE NUMBERS (memorize these)

### Final model (C=100, L2, balanced, full train, threshold 0.5) on the test set

| Metric | Value | Plain meaning |
|---|---|---|
| Accuracy | 0.839 | 83.9% of all rows classified right |
| Precision | 0.806 | when it alarms, 80.6% are real attacks |
| Recall | 0.933 | catches 93.3% of all attacks |
| F1 | 0.865 | harmonic mean of precision & recall |
| FPR | 0.276 | 27.6% of normal traffic falsely flagged |
| ROC-AUC | 0.957 | ranks a random attack above a random normal 95.7% of the time |
| PR-AUC | 0.968 | area under precision-recall curve (chance = 0.55) |
| Train time | 28.7 s | full 175,341 rows |

### Confusion matrix (threshold 0.5)

```
                 Predicted Normal   Predicted Attack
Actual Normal        26,790 (TN)       10,210 (FP)  ← false alarms
Actual Attack         3,036 (FN)       42,296 (TP)  ← missed attacks
```

- recall = 42,296/45,332 = **0.933**
- precision = 42,296/(42,296+10,210) = 42,296/52,506 = **0.806**
- FPR = 10,210/37,000 = **0.276**
- accuracy = (26,790+42,296)/82,332 = **0.839**

### Why 0.5 and not the tuned 0.3 — KNOW THIS STORY

1. **Fair comparison:** all four team models (LR, DT, SVM, RF) are compared at the same 0.5 threshold.
2. **Tuning didn't help on test:** max-F1 on validation picked 0.3 (validation F1 0.956 vs 0.951 at 0.5), but on TEST F1 at 0.3 is *lower* (0.853 vs 0.865) and FPR jumps to 38.6%. Validation tuning didn't transfer because of distribution shift.
3. **Why max-F1 drifted low:** F1 is on the attack class, and attacks are 68% of validation rows → false alarms on the small normal class barely dent F1. On test (55/45, harder normal traffic) the same move costs much more.

### Validation vs test gap (EXPECT this question)

At 0.5: validation F1 0.951 / FPR 0.103 / precision 0.952 → test F1 0.865 / FPR 0.276 / precision 0.806. Recall barely moves (0.949 → 0.933).
Three reasons: **prior shift** (68% → 55% attacks), **distribution shift in normal traffic** (train/test files not from the same pool), **duplicates** (42.4% of training rows → validation shares rows with training → optimistic).

### Team comparison (all at 0.5)

| Model | F1 | Recall | FPR | PR-AUC | Train time |
|---|---|---|---|---|---|
| **LR** | **0.865** | **0.933** | **0.276** | **0.968** | **28.7 s** |
| Decision Tree | 0.890 | 0.960 | 0.241 | 0.866 | 2.8 s |
| SVM | 0.853 | 0.986 | 0.399 | 0.965 | 27.6 s |
| Random Forest | 0.894 | 0.986 | 0.271 | 0.983 | 349.7 s |

LR: 2nd-best PR-AUC (ranking), beats SVM on F1 and FPR, but lowest recall — because of Fuzzers.

### Threshold trade-off on test (final model, for discussion only)

| Threshold | Recall | FPR | F1 | Reading |
|---|---|---|---|---|
| 0.3 | 97.9% | 38.6% | 0.853 | recall-first, 14.3k false alarms |
| 0.5 (reported) | 93.3% | 27.6% | 0.865 | shared team operating point |
| 0.6 | 89.6% | 17.5% | 0.879 | |
| 0.7 | 84.8% | 8.6% | 0.884 | test F1 peaks here |
| 0.9 | 72.2% | 0.6% | 0.836 | misses 28% of attacks |

Test is NOT used to choose — choosing 0.7 from this table would be leakage. Correct way: agreed FPR budget, chosen on validation.

### Coefficients (log-odds, selected config fit on the 80% split — `lr_coefficients.png`)

proto_tcp −56.6 (TCP leans normal), state_RST +43.6 (RST → attack), dttl +28.0, dload −17.0, dpkts +16.5, proto_igmp −13.8, dloss −11.7, state_CON −10.3.
Caveat: at C=100 one-hot coefficients aren't uniquely determined (dummies sum to one) → trust signs/ranking, and use permutation importance.

### Permutation importance (validation, raw columns, PR-AUC drop — `lr_permutation_importance.png`)

**proto 0.153, dttl 0.111, state 0.069, service 0.032, dpkts 0.032, dloss 0.031, dload 0.021, dmean 0.014, ct_state_ttl 0.011, ct_src_dport_ltm 0.009.**
dttl caveat: suspected UNSW-NB15 testbed artefact — flag it before he does.

### Per-category recall on test (final model, 0.5)

Generic 0.997, Backdoor 0.986, Reconnaissance 0.975, DoS 0.963, Shellcode 0.952, Worms 0.932 (n=44, ±7pp), Exploits 0.925, Analysis 0.914, **Fuzzers 0.700** (1,817 of the 3,036 missed attacks = 60%).
At the tuned 0.3: Fuzzers jumps to 0.927, everything else moves ≤ 4.5pp → Fuzzers scores sit just below 0.5.

### Quick facts

- Train 175,341 rows (~68% attacks), test 82,332 (~55% attacks; 45,332 attacks / 37,000 normal).
- 42 raw features → 192 after one-hot. 24 grid experiments. Selection split 140,272 / 35,069.
- Best validation PR-AUC 0.9926 (C=100, L2, balanced). Baseline (C=1 defaults) validation: F1 0.955, FPR 0.174, PR-AUC 0.992.
- L2 fit ~30 s; L1 up to ~5 min. Seed 42 everywhere.

---

## PART 2.5 — RESEARCH QUESTIONS (one-line answers)

- **RQ1 Model performance** (precision vs attack recall): at 0.5, precision 80.6% / recall 93.3% / FPR 27.6% / F1 0.865. PR-AUC 0.968 → the balance is set by the threshold; 0.3 → recall 97.8% / FPR 38.6%.
- **RQ2 Feature relevance:** proto, dttl, state, service, dpkts — "what kind of connection" + destination-side behaviour. dttl likely partly a testbed artefact.
- **RQ3 Rare attacks:** TWO kinds of imbalance. (a) Across categories: rare attacks are detected WELL (Worms 93%, Shellcode 95%, Backdoor 99%); size does NOT predict difficulty — Fuzzers (6,062 rows) is hardest at 70%. (b) In the binary split: attacks are the majority, so `balanced` down-weights them; at a shared 0.5 on validation it cost Fuzzers 20 pp, but with each weighting at its own tuned threshold they differ by ≤ 2.3 pp. Quotable: **"on this data, correcting the imbalance mostly acts as a threshold shift."**

---

## PART 3 — QUESTIONS THE DOCTOR WILL PROBABLY ASK (2-line answers)

1. **Why logistic regression?** Binary problem — exactly LR's shape; fast; interpretable via coefficients, which matters for justifying security alerts.
2. **What does LR compute?** Weighted sum of scaled features → sigmoid σ(z)=1/(1+e^(−z)) → P(attack); predict attack if P ≥ 0.5. Trained by minimizing log-loss + regularisation.
3. **Why scale features?** Unscaled huge-range columns dominate the sum, regularisation hits them unfairly, solver converges badly.
4. **Why one-hot?** proto/service/state are strings; one-hot avoids fake ordering.
5. **Why fit preprocessing on train only?** Leakage. It's inside the Pipeline, so `fit` only ever sees training data.
6. **Why 80/20 split + separate test set?** Train = fit, validation = choose, test = report once.
7. **Why retrain on the full training set?** Selection is done on 80/20; once the config is fixed, using all 175,341 rows gives the model more data. Test is still untouched until the single final evaluation.
8. **Why stratify / seed 42?** Same attack ratio in both halves; reproducible.
9. **What is C?** Inverse regularisation strength. C=100 won; PR-AUC plateaus from C ≥ 0.1, so no overfitting.
10. **L1 vs L2?** L1 zeroes coefficients (192→63 at C=1); L2 shrinks all. Same score, L2 ~5× faster.
11. **What does balanced do here?** Attacks are the majority → it down-weights attacks → fewer false alarms at 0.5 (validation FPR 16.6% → 10.3%).
12. **Why PR-AUC for selection?** Threshold-free, measures ranking of attacks above normal; accuracy misleads under imbalance.
13. **Why threshold 0.5?** Shared by all team models for a fair comparison; the validation-tuned 0.3 lowered test F1 (0.865 → 0.853) and raised FPR to 38.6%.
14. **Why is test worse than validation?** Prior shift (68%→55%), distribution shift in normal traffic, 42% duplicate training rows.
15. **What does the confusion matrix tell us?** 10,210 false alarms vs 3,036 missed attacks; 60% of misses are Fuzzers.
16. **What drives predictions?** proto, dttl, state, service, dpkts. Coefficients agree (proto_tcp −56.6, state_RST +43.6) but we trust permutation importance more at large C.
17. **Biggest weakness?** Fuzzers 70% recall and 27.6% FPR (alert fatigue). Also dttl testbed artefact.
18. **Why is the linear model limited?** A straight boundary can't separate overlapping classes like Fuzzers vs normal — the tree models (DT 0.960, RF 0.986 recall) do better there.
19. **How does LR compare to the team?** F1 3rd (0.865, above SVM), PR-AUC 2nd (0.968, after RF), FPR 3rd; ~12× faster to train than RF.
20. **What was the baseline?** C=1 defaults on validation: F1 0.955, FPR 0.174, PR-AUC 0.992. Tuning C barely moved PR-AUC; class weighting did the real work on FPR.
21. **Why did max-F1 tuning choose 0.3?** F1 is on the attack class (68% of validation) → false alarms barely dent it → search drifts low. On test (55/45) that hurt F1.
22. **What would you do differently?** Choose the threshold by an agreed FPR budget on validation; feature engineering for Fuzzers.

If asked something you can't answer: point to the artifacts — "the grid is in logistic_regression_experiments.csv, final metrics in lr_final_test_metrics.csv, the threshold sweep in lr_final_threshold_tradeoff.csv, per-category in lr_final_test_per_category_recall.csv."

---

## PART 4 — 60-SECOND ELEVATOR SUMMARY (rehearse this)

"We predict whether a network connection is an attack using logistic regression on UNSW-NB15. Numeric features are scaled and proto/service/state one-hot encoded inside a pipeline, so preprocessing never sees test data. We tuned C, penalty and class weight over 24 combinations on a validation split, selecting by PR-AUC — the winner is C=100, L2, balanced weights. We retrained it on the full training set and evaluated once on the official test set at the 0.5 threshold all our models share: it catches 93.3% of attacks at a 27.6% false-alarm rate, F1 0.865, PR-AUC 0.968, in under 30 seconds. Protocol, dttl and connection state drive the predictions. Rare attacks like Worms and Shellcode are caught well; the weak spot is Fuzzers at 70%, which overlap normal traffic too much for a linear boundary — that's where the tree models win. A threshold study shows 0.3 would catch 97.8% of attacks but push false alarms to 38.6%, so the operating point should be set by an agreed false-alarm budget."
