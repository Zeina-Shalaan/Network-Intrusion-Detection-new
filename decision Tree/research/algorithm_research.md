# Decision Tree Algorithm Research Notes

**Project:** Network Intrusion Detection Using Machine Learning (UNSW-NB15)  
**Task:** Binary Classification (`0` = Normal, `1` = Attack)  
**Assigned Algorithm:** Decision Tree Classifier (`sklearn.tree.DecisionTreeClassifier`)

---

## 1. Core Concept: How a Decision Tree Works
- **Supervised Learning:** Learns decision rules from labeled historical network connections, where inputs are traffic features ($X$) and the output is `label` ($y \in \{0, 1\}$).
- **Tree Structure:**
  - **Root Node:** The top node containing all training data; asks the first, most informative split question.
  - **Internal Nodes:** Intermediate threshold questions (e.g., `sbytes <= 500`) that further divide traffic.
  - **Branches:** Outcomes of a test (`True` / `False`).
  - **Leaf Nodes:** Terminal nodes that output a class prediction (`0` or `1`) and class proportions/probabilities.
- **Prediction:** A new network connection starts at the root, follows branches matching its feature values, and receives the prediction of the leaf it reaches.

---

## 2. Splitting Criteria (How the Tree Learns)
At each node, the tree searches across features and thresholds to find the split that makes child nodes as **pure** (mostly one class) as possible.

### Gini Impurity (`criterion="gini"`, default)
For binary classification with class proportions $p_0$ (Normal) and $p_1$ (Attack):

$$\text{Gini} = 1 - (p_0^2 + p_1^2)$$

- `0.0` = completely pure node (all Normal or all Attack).
- `0.5` = maximum impurity (50/50 split).
- The tree selects the split that minimizes the weighted average Gini impurity of the child nodes.

### Entropy & Information Gain (`criterion="entropy"`)
Entropy measures disorder in a node:

$$H = -\left(p_0 \log_2(p_0) + p_1 \log_2(p_1)\right)$$

- `0.0` = completely pure node.
- `1.0` = maximum disorder (50/50 split).
- **Information Gain** is the reduction in weighted entropy after a split; the tree picks the split with the highest Information Gain.

---

## 3. Tree Complexity, Overfitting, and Pruning
- **Underfitting:** A tree that is too shallow (e.g., very small `max_depth`) cannot capture attack patterns, performing poorly on both training and unseen traffic.
- **Overfitting:** An unrestricted tree (`max_depth=None`, `min_samples_leaf=1`) grows until leaves are pure, memorizing noise and rare quirks in training traffic. It scores very high on training data but degrades on validation/test data.
- **Pre-Pruning:** Stopping tree growth early using complexity constraints (`max_depth`, `min_samples_split`, `min_samples_leaf`).
- **Post-Pruning:** Growing a full tree and trimming weak subtrees afterward (e.g., cost-complexity pruning via `ccp_alpha`).

---

## 4. Handling Class Imbalance (`class_weight`)
- By default (`class_weight=None`), every misclassified record has weight `1`.
- With `class_weight="balanced"`, each binary class $c \in \{0, 1\}$ receives weight:

$$w_c = \frac{N}{2 \times N_c}$$

- **Important Limitation for RQ3:** `class_weight="balanced"` only rebalances **Normal (`0`) vs. Attack (`1`)** overall; it does **not** independently rebalance the nine underlying attack categories in `attack_cat`.

---

## 5. Suitability for Network Intrusion Detection
- **Advantages:**
  - High interpretability: Security analysts can inspect exact `if-then` decision paths.
  - No feature scaling required (invariant to monotonic transformations of numerical features).
  - Fast inference once trained, suitable for classifying high-volume network connections.
  - Naturally captures non-linear interactions across traffic features.
- **Disadvantages:**
  - High variance / instability: small changes in training data can alter tree structure (addressed by ensemble methods like Random Forest).
  - Prone to overfitting without depth or leaf constraints.
  - Axis-aligned splits test one feature per node, which can be less efficient for diagonal boundaries.

---

## 6. Key `DecisionTreeClassifier` Parameters (scikit-learn)
| Parameter | Role | Effect on Model & Experiment Mapping |
| :--- | :--- | :--- |
| `criterion` | Split quality metric (`"gini"` or `"entropy"`) | Compares impurity vs. information gain (Experiment 2) |
| `max_depth` | Maximum depth of the tree (`None` or int) | Controls tree complexity and overfitting (Experiment 1) |
| `min_samples_split` | Minimum samples needed to split an internal node (default `2`) | Higher values prevent splitting small, noisy groups (Experiment 3) |
| `min_samples_leaf` | Minimum samples required in a leaf node (default `1`) | Higher values smooth boundaries and resist noise (Experiment 4) |
| `class_weight` | Weights per binary class (`None` or `"balanced"`) | Shifts focus toward detecting minority binary class (Experiment 5) |
| `random_state` | Seed for tie-breaking (e.g., `42`) | Ensures reproducible trees across runs |
