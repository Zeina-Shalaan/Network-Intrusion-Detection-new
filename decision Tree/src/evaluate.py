import json
from pathlib import Path 
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns 
from sklearn.metrics import (
    accuracy_score, #percentage of correct predictions
    average_precision_score, #average precision of correct predictions
    classification_report,
    confusion_matrix, #counts correct and incorrect predictions
    f1_score, #balance between precision and recall
    precision_recall_curve,
    precision_score, #predictis attacks actually attacks
    recall_score, #how many actual attacks detected
    roc_auc_score, #how well the model distinguishes between classes
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

try:
    from src.preprocessing import load_raw_data, make_train_val_split, split_features_and_targets
except ImportError:
    from preprocessing import load_raw_data, make_train_val_split, split_features_and_targets

 
 #
def compute_binary_metrics(y_true, y_pred, y_prob=None):
    #calculate the confusion matrix values
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel() #flattens a multi-dimensional into one-dimensional array
    #calculates the false postive rate 
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0 #avoid devision by zero

    #store the evaluation results metrics
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), #tells scikit that attack is the +ve class
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), #if deno is zero return a zero
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fpr": float(fpr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

   #calculated only if y_predictied exists
   #y_pred: the final predicted class.
   #y_prob: the score associated with being an Attack.
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob)) #measures the relationship between precision and recall 
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))

    return metrics #returns a dictionary 

#creates a visual confusion matrix and save it 
def plot_confusion_matrix(y_true, y_pred, title, save_path): #actual labels,predictied label
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]) #calculagte the matrix
    out_path = Path(save_path) #prepare path
    out_path.parent.mkdir(parents=True, exist_ok=True) #create folder if it does not exist

    fig, ax = plt.subplots(figsize=(5, 4)) #create the figure
    sns.heatmap(
        cm,
        annot=True, #display numbers inside cell
        fmt="d", #display as integers
        cmap="Blues", 
        xticklabels=["Normal (0)", "Attack (1)"], #lables the predictied
        yticklabels=["Normal (0)", "Attack (1)"], #labels the actual class
        ax=ax, #draws the heatmap
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    plt.tight_layout() #adjust spacing
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_and_pr_curves(y_true, y_prob, roc_auc, pr_auc, out_dir="results"):
    """Plot and save the ROC curve and Precision-Recall curve."""
    results_path = Path(out_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    # ROC curve
    #shows relationship between flase positive and true positive
    fpr_vals, tpr_vals, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr_vals, tpr_vals, color="#105aa3", label=f"Decision Tree (ROC-AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Baseline")
    ax.set_title("Official Test Set — ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_path / "final_roc_curve.png", dpi=150)
    plt.close(fig)

    # Precision-Recall curve
    #shows relationship between precision and recall
    prec_vals, rec_vals, _ = precision_recall_curve(y_true, y_prob)
    baseline_rate = float(pd.Series(y_true).mean())
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rec_vals, prec_vals, color="#c25b87", label=f"Decision Tree (PR-AUC = {pr_auc:.4f})")
    ax.axhline(baseline_rate, color="gray", linestyle="--", label=f"Positive Rate ({baseline_rate:.4f})")
    ax.set_title("Official Test Set — Precision-Recall Curve")
    ax.set_xlabel("Recall (Attack)")
    ax.set_ylabel("Precision (Attack)")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_path / "final_pr_curve.png", dpi=150)
    plt.close(fig)


def evaluate_final_test(
    model_path="saved_model/final_dt_model.joblib", #final traine decison tree
    bundle_path="data/processed/final_test_bundle.joblib",#the prepared test data
    out_dir="results",#where the outputs will be stored
):
    #Evaluate the locked final Decision Tree once on the official test set
    model = joblib.load(model_path) #loads the trained decision tree
    bundle = joblib.load(bundle_path) # loads the data
    X_test = bundle["X_test"] #extracts the test data
    y_test = bundle["y_test"] #extracts the true labels
    cat_test = bundle["cat_test"] #extracts the attack categories

    y_pred = model.predict(X_test) #generate predictions
    y_prob = model.predict_proba(X_test)[:, 1]#generate predicted prob
    metrics = compute_binary_metrics(y_test, y_pred, y_prob)
    #add info about final model to the metrics dictionary
    metrics["train_time_sec"] = bundle["train_time_sec"]
    metrics["actual_depth"] = bundle["actual_depth"]
    metrics["n_leaves"] = bundle["n_leaves"]

     
    results_path = Path(out_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    # Save row-aligned predictions, probabilities, and attack_cat for integration & RQ3
    preds_df = pd.DataFrame({
        "y_true": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "attack_cat": cat_test,
    })
    preds_df.to_csv(results_path / "test_predictions.csv", index=False)#save as csv file

    # Save metrics JSON and classification report
    (results_path / "final_test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report_text = classification_report(
        y_test, y_pred, target_names=["Normal (0)", "Attack (1)"], digits=4
    )
    (results_path / "final_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )

    # Save confusion matrix, ROC curve, and PR curve
    plot_confusion_matrix(
        y_test,
        y_pred,
        title="Final Decision Tree — Official Test Confusion Matrix",
        save_path=results_path / "final_confusion_matrix.png",
    )
    plot_roc_and_pr_curves(
        y_test, y_prob, metrics["roc_auc"], metrics["pr_auc"], out_dir=out_dir
    )

    print("Official Test Set Results (Final Decision Tree):")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\nClassification Report:")
    print(report_text)



def run_rq3_rare_attack_analysis(
    preds_path="results/test_predictions.csv", #contains the final model's predictions on the official test set  
    preprocessor_path="saved_model/preprocessor_final.joblib", #contains preprocessing pipeline
    bundle_path="data/processed/final_test_bundle.joblib",#contains the prepared test data
    out_dir="results", #folder where the RQ3 results will be saved 
):
    preds_df = pd.read_csv(preds_path) #final model's predictions on the official test set
    preds_df["attack_cat"] = preds_df["attack_cat"].astype(str).str.strip() #converts value to strings and removes unnecessary spaces from the beginning and end

     #load the original data
    train_df, _ = load_raw_data()
    X_full_train, y_full_train, cat_full_train = split_features_and_targets(train_df)

   #load the preprocessor and the test bundle
    preprocessor = joblib.load(preprocessor_path) #pipeline fitted on the official training dataset
    bundle = joblib.load(bundle_path) #dictionary containing the prepared test data and other info
    feature_names = bundle["feature_names"] #names of transfomred features
    #transforms the complete training features using the alreadyfitted preprocessor
    
    #preprocessor.transform(X_full_train) applies One-Hot Encoding and the other preprocessing steps
    #pd.DataFrame() converts the resulting array into a DataFrame
    #columns=feature_names attaches the correct feature names
    X_train_enc = pd.DataFrame(preprocessor.transform(X_full_train), columns=feature_names)

     #cretae another decision tree that is balanced 
    balanced_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        #tells the classifier to automatically assign higher weights to the less frequent binary class during training
        class_weight="balanced",
        random_state=42,
    )
    #train the balanced DT using the official training dataset
    balanced_model.fit(X_train_enc, y_full_train)
    #use the balanced model to predict the offical test records
    #added as new coloumn in pred_df
    preds_df["y_pred_balanced"] = balanced_model.predict(bundle["X_test"])

    #cpunts how many each attack category appears in the training dataset
    train_counts = cat_full_train.value_counts().to_dict()
    attack_categories = [
        "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
        "Analysis", "Backdoor", "Shellcode", "Worms",
    ]

    rows = []
    #loop through every attack category
    #each cat represents the current category
    #sub fitlers the prediction DF to only include attackes belonging to the current category
    for cat in attack_categories:
        sub = preds_df[preds_df["attack_cat"] == cat]
        total_test = len(sub) #count test records and detected attacks
        det_default = int((sub["y_pred"] == 1).sum())#count of detected attacks
        det_balanced = int((sub["y_pred_balanced"] == 1).sum())#count of detected attacks by the balanced model
        rec_default = det_default / total_test if total_test > 0 else 0.0 #recall for the default model
        rec_balanced = det_balanced / total_test if total_test > 0 else 0.0 #recall for the balanced model
         #storing the results
        rows.append({
            "Attack_Category": cat,
            "Train_Records": int(train_counts.get(cat, 0)),
            "Test_Records": int(total_test),
            "Detected_Default": det_default,
            "Recall_Default": round(rec_default, 4),
            "Detected_Balanced": det_balanced,
            "Recall_Balanced": round(rec_balanced, 4),
            "Recall_Diff": round(rec_balanced - rec_default, 4),
        })

    rq3_df = pd.DataFrame(rows) #converts the list of dictionaries into Pandas DF
    #saving the results
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rq3_df.to_csv(out_path / "rq3_category_recall.csv", index=False)

    print("\nRQ3 — Per-Category Recall on Official Test Set (Binary Decision Tree):")
    print(rq3_df.to_string(index=False))

    # Plot category recall sorted from rarest to most frequent
    plot_df = rq3_df.sort_values("Train_Records", ascending=True)
    y_pos = range(len(plot_df))
    labels = [f"{r['Attack_Category']} (train={r['Train_Records']:,})" for _, r in plot_df.iterrows()]

    fig, ax = plt.subplots(figsize=(9, 5))
    bar_h = 0.38
    ax.barh([p + bar_h / 2 for p in y_pos], plot_df["Recall_Default"], height=bar_h,
            color="#3b337a", label="Default / Final Model (class_weight=None)")
    ax.barh([p - bar_h / 2 for p in y_pos], plot_df["Recall_Balanced"], height=bar_h,
            color="#62a0de", label="Balanced Weights (class_weight='balanced')")

    ax.set_yticks(list(y_pos)) #sets the category positions
    ax.set_yticklabels(labels)#display the category names
    ax.set_xlim(0, 1.05) #set x axis from 0 to 1.05
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]) #set ticks on x axis
    ax.set_xlabel("Recall (Detected / Total in Category)") #set x axis label
    ax.set_title("RQ3: Binary Decision Tree Recall by Attack Category") #set title
    ax.legend(loc="lower right")
    ax.grid(True, axis="x", alpha=0.3) #adds vertical refrence lines

    plt.tight_layout()
    plt.savefig(out_path / "rq3_rare_attack_recall.png", dpi=150)
    plt.close(fig)


#permutation importance
#this function calculates how much the F1 score drops when a feature is randomly shuffled
#it helps to identify the most important features for the model predictions

def compute_permutation_importance(pipeline, X_val, y_val, n_repeats=10, random_state=42):
     #create a random number generator 
    rng = np.random.default_rng(random_state)
    #calculate baseline f1-score
    baseline_f1 = f1_score(y_val, pipeline.predict(X_val), pos_label=1)

   #prepare the results and copy the validation data 
    rows = []
    X_work = X_val.copy() #creates a separate copy of the validation data to shuffle
    for col in X_val.columns: #loop through every feature
        orig_values = X_val[col].to_numpy() #stores the original values of the current feature
        drops = [] #create an empty list for F1-drops
        #repeat the permutantion experiment
        for _ in range(n_repeats):
            X_work[col] = rng.permutation(orig_values)
            #only current feature shuffled  others remain unchanged
            perm_f1 = f1_score(y_val, pipeline.predict(X_work), pos_label=1)#calculates f1 on shuffled data 
            drops.append(baseline_f1 - perm_f1)#calculate f1-drops
        X_work[col] = orig_values  #restore original feature
         #store imp results
        rows.append({
            "feature": col, #feautre name
            "importance_mean": float(np.mean(drops)), #avergae F1-score decrease across all repetitions
            "importance_std": float(np.std(drops)),#standard deviation 
        })

    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def run_rq2_feature_relevance(
    n_repeats=10, #each feautre will be shuffled 10 times during permutation importance
    final_model_path="saved_model/final_dt_model.joblib", #location of the final trained DT
    dev_preprocessor_path="saved_model/preprocessor_dev.joblib", #location of the preprocessor used for model development
    bundle_path="data/processed/final_test_bundle.joblib", #location of the test bundle containing feature names and label
    out_dir="results", #directory where the results will be saved
):
   #create the output folder
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Built in Gini feature from the final trained Decision Tree
    final_model = joblib.load(final_model_path)
    bundle = joblib.load(bundle_path)
    feature_names = bundle["feature_names"]

   #creates a dataframe 
    builtin_df = pd.DataFrame({
        "feature": feature_names, #name of each encoded feature
        "importance": final_model.feature_importances_, #giniscore for each feature
    }).sort_values("importance", ascending=False).reset_index(drop=True) #sorting values 
    builtin_top10 = builtin_df.head(10).copy() #select the top 10 features
    builtin_top10.to_csv(out_path / "rq2_builtin_importance_top10.csv", index=False) #save the top feautres

    #Permutation importance on validation data, permuting original 42 features
    train_df, _ = load_raw_data()
    X_train_raw, X_val_raw, y_train, y_val, _, _ = make_train_val_split(train_df) #split data into training and validation sets
    dev_prep = joblib.load(dev_preprocessor_path) #load preprocessor

    #create another DT using same hyperparameters
    dev_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight=None,
        random_state=42,
    )
    #transform and train data 
    X_train_enc = dev_prep.transform(X_train_raw)
    dev_model.fit(X_train_enc, y_train)

   #create pipeline 
   #Preprocesses the original validation data
   #Sends the processed data to the Decision Tree
   #Returns the predictions
    pipe = Pipeline([("prep", dev_prep), ("clf", dev_model)])
    perm_df = compute_permutation_importance(
        pipe,
        X_val_raw, #contains the original features not the encoded ones
        y_val,
        n_repeats=n_repeats,
        random_state=42,
    )
    #save the complete permutation importance tbale
    perm_df.to_csv(out_path / "rq2_permutation_importance.csv", index=False) #select the top 10 features in a seperate csv file
    perm_top10 = perm_df.head(10).copy()
    perm_top10.to_csv(out_path / "rq2_permutation_importance_top10.csv", index=False)

    print("\nRQ2 — Top 10 Built-in Decision Tree Features (Gini Importance):")
    print(builtin_top10.to_string(index=False))
    print(f"\nRQ2 — Top 10 Permutation Importance Features (Val F1, n_repeats={n_repeats}):")
    print(perm_top10.to_string(index=False))

    # Plot both Top 10 rankings side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5)) 

    b_plot = builtin_top10.iloc[::-1] #reverses the order for horizontal bar plot most important feature appears at the top of the bar
    ax1.barh(b_plot["feature"], b_plot["importance"], color="#3b337a") #creates the barplot for built in tree importance
    ax1.set_title("Top 10 Built-in Tree Importance (Gini)")
    ax1.set_xlabel("Normalized Impurity Reduction")
    ax1.grid(True, axis="x", alpha=0.3)

    p_plot = perm_top10.iloc[::-1] #reverse the permutation feature importance results so the most imp appears at the top
    ax2.barh(p_plot["feature"], p_plot["importance_mean"], xerr=p_plot["importance_std"], color="#62a0de")
    ax2.set_title(f"Top 10 Permutation Importance (Val F1, n={n_repeats})")
    ax2.set_xlabel("Mean Attack F1 Drop When Shuffled")
    ax2.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path / "rq2_feature_importance.png", dpi=150)
    plt.close(fig)


#explains the decision made by decision tree 
def trace_sample_path(model, row_df, feature_names): #trained DT, one sample row ,Names of feautres used by model
    """Return the readable if-then split path for a single sample DataFrame row."""
    tree = model.tree_ #access the whole tree
    node_indicator = model.decision_path(row_df) #find path followed by the sample
    node_ids = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]#determine which nodes samples passes through from the root node to its final leaf

    steps = []
    for node_id in node_ids[:-1]:
        feat_idx = tree.feature[node_id] #get the index feauter of the  feature used at the current decision node
        feat_name = feature_names[feat_idx] #uses the index to retrieve the corresponding feature name
        thresh = tree.threshold[node_id] #get numerical threshold used by the DT at that node
        val = float(row_df.iloc[0, feat_idx]) #get samp;e feautre value (select first row, select relevant coloumn)
        direction = "<=" if val <= thresh else ">" #determine the directipn  if less than or equal to the threshold follow left else right
        steps.append(f"  - {feat_name} = {val:.4g} {direction} {thresh:.4g}")

    leaf_id = node_ids[-1]
    counts = tree.value[leaf_id][0]
    pred_class = int(model.predict(row_df)[0]) #get predictied class
    prob_attack = float(model.predict_proba(row_df)[0, 1])
    return steps, pred_class, prob_attack, counts #returns decision conditions,predicted class, attack probability and leaf class


#explain how the model makes decison when tree becomes complicated
def run_tree_interpretability(
    model_path="saved_model/final_dt_model.joblib",
    bundle_path="data/processed/final_test_bundle.joblib",
    out_dir="results",
):
    #Create a readable top-3 tree visualization, rules text, and example paths
    model = joblib.load(model_path) #location of the saved final DT
    bundle = joblib.load(bundle_path) #location of prepared test data
    X_test = bundle["X_test"]  #preprocessed test features
    y_test = bundle["y_test"] #actual binary test labels
    cat_test = bundle["cat_test"] #actual detailed attack categories
    feature_names = bundle["feature_names"] #names of the processed features

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    #Readable top 3 levels visualization (actual final model remains depth=20)
    #large figure for tree vizualzation
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(
        model,
        max_depth=3,
        feature_names=feature_names,
        class_names=["Normal", "Attack"],
        filled=True,
        rounded=True,
        proportion=True,
        fontsize=9,
        ax=ax,
    )
    #show only the upper portion
    ax.set_title("Final Decision Tree — Top 3 Levels (Full Model Depth = 20, Leaves = 3,027)", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path / "final_tree_top3.png", dpi=150)
    plt.close(fig)

    # Export readable text rules (top 3 levels)
    rules_text = export_text(model, feature_names=feature_names, max_depth=3)
    (out_path / "tree_top_rules.txt").write_text(rules_text, encoding="utf-8")

    # Trace two real test examples: one Normal and one detected Worms attack
    preds = model.predict(X_test)
    #select the classified normal example
    normal_idx = int(y_test[(y_test == 0) & (preds == 0)].index[0])
    #select the detected worms attack
    worms_idx = int(y_test[(cat_test == "Worms") & (preds == 1)].index[0])
    #creates a list containing the headinf for the decision path report
    lines = ["=== Decision Path Examples (Final Decision Tree, Depth=20) ===\n"]
    for label_desc, idx in [("Example 1: Correctly Classified Normal Traffic", normal_idx),
                            ("Example 2: Correctly Detected Rare 'Worms' Attack", worms_idx)]:
       #trace each sample decision path
        steps, pred_cls, prob_atk, counts = trace_sample_path(model, X_test.iloc[[idx]], feature_names)
        lines.append(f"{label_desc} (Test Row #{idx}, attack_cat={cat_test.iloc[idx]})") #record the example info
        lines.append(f"  Path depth: {len(steps)} splits -> Predicted: {'Attack (1)' if pred_cls == 1 else 'Normal (0)'} (P(Attack)={prob_atk:.4f})")
        lines.extend(steps)
        lines.append("")

    paths_text = "\n".join(lines)
    (out_path / "decision_paths_examples.txt").write_text(paths_text, encoding="utf-8")

    print("Top 3 Levels Rules:\n")
    print(rules_text)
    print(paths_text)


if __name__ == "__main__":
    run_tree_interpretability()
