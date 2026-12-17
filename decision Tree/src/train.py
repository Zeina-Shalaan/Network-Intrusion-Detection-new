from pathlib import Path
import time #measure how long model training takes
import joblib #Loads and saves processed data and trained models
import matplotlib.pyplot as plt
import pandas as pd #Loads and saves processed data and trained models
from sklearn.tree import DecisionTreeClassifier 

try: #try importing using the project package path
    from src.evaluate import compute_binary_metrics, plot_confusion_matrix
    from src.preprocessing import (
        CATEGORICAL_COLS,
        build_preprocessor,
        load_raw_data,
        split_features_and_targets,
    )
except ImportError: #if that import fails try to from evaluate
    from evaluate import compute_binary_metrics, plot_confusion_matrix
    from preprocessing import (
        CATEGORICAL_COLS,
        build_preprocessor,
        load_raw_data,
        split_features_and_targets,
    )

RANDOM_STATE = 42 #define a random seed so that the decision tree 
#random behaviour is reproducible when the same data are used

#loads the processed  dataset that were saved
def load_processed_splits(processed_path="data/processed/processed_splits.joblib"):
    data = joblib.load(processed_path) #to load the saved dictionary from the file
    return data["X_train"], data["X_val"], data["y_train"], data["y_val"] #return only the training and validation features and labels

#receives the training and validation data 
def train_and_evaluate_dt(
    X_train, #training input features
    y_train, #training labels
    X_val, #validation input features
    y_val, #actual validation labels
    criterion="gini", #how tree measures the quality using gini impurity 
    max_depth=None, 
    min_samples_split=2, #min number of samples required to split a node
    min_samples_leaf=1,  #min number of samples allowed in a leaf node
    class_weight=None,
    random_state=RANDOM_STATE,
):
   #create the decision tree
   #makes function reusable later
    model = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )

    #measure training time
    start_time = time.perf_counter() #records the starting time imediatly bef training
    model.fit(X_train, y_train) #actual training happens here
    train_time = time.perf_counter() - start_time #calculates time taken
    #to see training efficieny too

    #make predictions
    train_pred = model.predict(X_train) #asks model to predict the classes of training data
    val_pred = model.predict(X_val) #sks the model to predict the classes of the validation data
    val_prob = model.predict_proba(X_val)[:, 1]#probability assigned to each class

    #calculate training accuracy and validation metrics
    #1 as True
    #0 as False
    train_acc = float((train_pred == y_train).mean()) #compares every prediction with its actual label ,and calculates the proportion
    #calls function from evaluate.py to calculate metrics
    val_metrics = compute_binary_metrics(y_val, val_pred, val_prob)

    #It compares the actual validation labels with the predicted labels and probabilities, then calculates:
    #Accuracy,Precision,Recall,F1-score,FPR,TN, FP, FN, TP,  ROC-AUC, PR-AUC

   #dictionary collecting the oiomportant info about the experiment
   #which settings used to train the model
    summary = {
        "criterion": criterion,
        "max_depth": "None" if max_depth is None else max_depth, #if depth is none then store none
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "class_weight": "None" if class_weight is None else class_weight, 
        "actual_depth": int(model.get_depth()), #actual depth reached by model
        "n_leaves": int(model.get_n_leaves()), #the number of leaf nodes
        "train_time_sec": round(train_time, 4), #how long training took
        "train_accuracy": round(train_acc, 4), #accuracy on training data
        #validation performance
        "val_accuracy": round(val_metrics["accuracy"], 4),
        "val_precision": round(val_metrics["precision"], 4),
        "val_recall": round(val_metrics["recall"], 4),
        "val_f1": round(val_metrics["f1"], 4),
        "val_fpr": round(val_metrics["fpr"], 4),
        "val_roc_auc": round(val_metrics["roc_auc"], 4),
        "val_pr_auc": round(val_metrics["pr_auc"], 4),
    }
    #the training decision tree
    #its configuration and preformance summary
    #its validation predictions
    #the complete validation metrics
    return model, summary, val_pred, val_metrics 


#saves in a csv file
def log_experiment(row_dict, log_path="experiments/experiment_log.csv"):
    path = Path(log_path) #creates a path object for the experiment log
    path.parent.mkdir(parents=True, exist_ok=True)#creates the experiments folder if it doesn't exist
    new_row = pd.DataFrame([row_dict])#Convert the experiment dictionary into a one row pandas DF
    #we want the dictionary to represent one row in the table

   #check if the experiment csv file exists
    if path.exists():
        df = pd.read_csv(path) #if exists load its exisiting records
        df = df[df["experiment_id"] != row_dict["experiment_id"]] #removes any existing row with the same experiment Id
        df = pd.concat([df, new_row], ignore_index=True) #Combines the existing experiment records with the new experiment row   
    else:
        df = new_row

    df.to_csv(path, index=False)#save the updated experiment as a csv file


#brings everything together and runs our first decision tree
#starting model
def run_baseline():
    X_train, X_val, y_train, y_val = load_processed_splits() #call fun to retrieve the training and validation datasets

    model, summary, val_pred, val_metrics = train_and_evaluate_dt(
        X_train, y_train, X_val, y_val
    ) 
    #creates the saved_model folder if it doesn't exist
    Path("saved_model").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, "saved_model/baseline_dt.joblib", compress=3) #save the model

    #generate the matrix
    plot_confusion_matrix(
        y_val,
        val_pred,
        title="Baseline Decision Tree — Validation Confusion Matrix",
        save_path="results/baseline_confusion_matrix.png",
    )

   #record the experiment
    row = {"experiment_id": "baseline", "phase": "Phase 6", **summary, "notes": "Default parameters"}
    log_experiment(row) #save the exoeriment info

  #loop through every parameter and print
    print("Baseline Decision Tree (Validation Results):")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"  Confusion Matrix -> TN={val_metrics['tn']}, FP={val_metrics['fp']}, FN={val_metrics['fn']}, TP={val_metrics['tp']}")


def run_depth_experiment():
    #Experiment 1: Compare different max_depth values on validation data
    X_train, X_val, y_train, y_val = load_processed_splits() #load the data from preprocessing.py
    depths = [3, 5, 8, 10, 12, 15, 20, None] #different max_depths
    results = [] #results of each experiment inside it

    for d in depths: #loop through each depth list one at a time and call it d
        _, summary, _, _ = train_and_evaluate_dt( #_ means not needing this returned value right now
            X_train, y_train, X_val, y_val, max_depth=d #receive four returned values from train_and_evaluate_dt()
        )
        label = "None" if d is None else str(d) #converts d to string if it is None
        row = { #create a row for each experiment
            "experiment_id": f"exp1_depth_{label}",
            "phase": "Phase 7 - Exp 1",
            **summary, #dictionary unpacking takes all the key value inside summary and inserts them into row
            "notes": f"Compare max_depth={label}",
        }
        log_experiment(row) #save the experiment row into the csv file
        results.append(summary) #add the summary to our temporary python list

    df = pd.DataFrame(results) #8 dictionaries one for each depth into DF
    cols = [ #coloumns to display
        "max_depth", "actual_depth", "n_leaves",
        "train_accuracy", "val_accuracy", "val_precision",
        "val_recall", "val_f1", "val_fpr", "val_pr_auc", "train_time_sec",
    ]
    print("\nExperiment 1 — max_depth Comparison (Validation):")
    print(df[cols].to_string(index=False)) 

    # Plot train accuracy vs validation accuracy/F1 and FPR across depths
    #list comprehesion
    labels = [str(x) for x in df["max_depth"]] 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(labels, df["train_accuracy"], marker="o",color="#6482AD", label="Train Accuracy")
    ax1.plot(labels, df["val_accuracy"], marker="o",color="#81E4F8", label="Val Accuracy")
    ax1.plot(labels, df["val_f1"], marker="s",color="#9854AB", label="Val F1")
    ax1.set_title("Experiment 1: Depth vs Accuracy & F1")
    ax1.set_xlabel("max_depth")
    ax1.set_ylabel("Score")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(labels, df["val_fpr"], marker="o", color="#C66B73", label="Val FPR")
    ax2.set_title("Experiment 1: Depth vs False Positive Rate")
    ax2.set_xlabel("max_depth")
    ax2.set_ylabel("FPR")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/exp1_max_depth.png", dpi=150)
    plt.close(fig)


def run_criterion_experiment():
  #experimwent 2: compare between gini vs entropy
    X_train, X_val, y_train, y_val = load_processed_splits() #load the same training and validation data
    #Gini:class impurity
    #Entropy: class uncertainty
    criteria = ["gini", "entropy"] #criteria 
    depths = [10, 15, 20, None] #depths
    results = []
 
   #nested loop 
   #outer loop selects the criterion 
   #inner loop tests all for depths for the criterion
    for crit in criteria:
        for d in depths:
            #same training function from experiment 1
            _, summary, _, _ = train_and_evaluate_dt(
                X_train, y_train, X_val, y_val, criterion=crit, max_depth=d #tell model to use gini or entropy
                #tells model the maximum depth
            )
            label = "None" if d is None else str(d)
            row = {
                "experiment_id": f"exp2_{crit}_depth_{label}",
                "phase": "Phase 7 - Exp 2",
                **summary, #inserts all the metrics and parameters returned by the training function
                "notes": f"Compare criterion={crit}, max_depth={label}",
            }
            log_experiment(row)
            results.append(summary)

    df = pd.DataFrame(results) #comparison table
    cols = [ #into a pandas dataframe
        "criterion", "max_depth", "actual_depth", "n_leaves",
        "val_accuracy", "val_precision", "val_recall",
        "val_f1", "val_fpr", "val_pr_auc", "train_time_sec",
    ]
    print("\nExperiment 2 — Gini vs Entropy Comparison (Validation):")
    print(df[cols].to_string(index=False)) #display all results 

  #create two graphs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"gini": "#0e062b", "entropy": "#105aa3"}
    #shows markers o or s for gini or entropy
    for crit, marker in [("gini", "o"), ("entropy", "s")]:
        sub = df[df["criterion"] == crit] #filters the dataframe
        x_labels = [str(x) for x in sub["max_depth"]] #extract the depth value
        ax1.plot(x_labels, sub["val_f1"], marker=marker, color=colors[crit], label=crit)
        ax2.plot(x_labels, sub["val_fpr"], marker=marker, color=colors[crit], label=crit)

    ax1.set_title("Experiment 2: Gini vs Entropy (Val F1)")
    ax1.set_xlabel("max_depth")
    ax1.set_ylabel("Validation F1")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Experiment 2: Gini vs Entropy (Val FPR)")
    ax2.set_xlabel("max_depth")
    ax2.set_ylabel("Validation FPR")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/exp2_criterion.png", dpi=150)
    plt.close(fig)



    fig, ax3 = plt.subplots(figsize=(6, 4))

    for crit, marker in [("gini", "o"), ("entropy", "s")]:
        sub = df[df["criterion"] == crit]
        x_labels = [str(x) for x in sub["max_depth"]]

        ax3.plot(x_labels, sub["val_precision"],
                 marker=marker, label=f"{crit} Precision")

        ax3.plot(x_labels, sub["val_recall"],
                 marker=marker, linestyle="--",
                 label=f"{crit} Recall")

    ax3.set_title("Experiment 2: Precision vs Recall")
    ax3.set_xlabel("max_depth")
    ax3.set_ylabel("Score")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/exp2_precision_recall.png", dpi=150)
    plt.close(fig)


def run_min_samples_split_experiment():
    #Experiment 3: Compare min_samples_split values with max_depth=20 and gini
    X_train, X_val, y_train, y_val = load_processed_splits()
    split_values = [2, 10, 20, 50, 100, 200] #hyperparameter that determines the min number of samples a node must contain
    #before being split 
    results = []

   #changing sample split in each iteration
   #gini fixed
   #max depth=20 fixed
    for s in split_values: #current value being tested
        _, summary, _, _ = train_and_evaluate_dt(
            X_train, y_train, X_val, y_val,
            criterion="gini", max_depth=20, min_samples_split=s,
        )
        row = {
            "experiment_id": f"exp3_split_{s}",
            "phase": "Phase 7 - Exp 3",
            **summary,
            "notes": f"Compare min_samples_split={s} at max_depth=20",
        }
        log_experiment(row)
        results.append(summary)

    df = pd.DataFrame(results)
    cols = [
        #value we are testing #the depth the trained tree reached
        #the number of lead nodes in the tree
        #these are added to understand preformance & and how changing parameter changes complexity
        "min_samples_split", "actual_depth", "n_leaves",
        "train_accuracy", "val_accuracy", "val_precision",
        "val_recall", "val_f1", "val_fpr", "val_pr_auc", "train_time_sec",
    ]
    print("\nExperiment 3 — min_samples_split Comparison (Validation):")
    print(df[cols].to_string(index=False))

    x_labels = [str(s) for s in df["min_samples_split"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(x_labels, df["train_accuracy"], marker="o", color="#6482AD", label="Train Accuracy")
    ax1.plot(x_labels, df["val_accuracy"], marker="o", color="#398A9B", label="Val Accuracy")
    ax1.plot(x_labels, df["val_f1"], marker="s", color="#9854AB", label="Val F1")
    ax1.set_title("Experiment 3: min_samples_split vs Accuracy & F1")
    ax1.set_xlabel("min_samples_split")
    ax1.set_ylabel("Score")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(x_labels, df["val_fpr"], marker="o", color="#C66B73", label="Val FPR")
    ax2.set_title("Experiment 3: min_samples_split vs FPR")
    ax2.set_xlabel("min_samples_split")
    ax2.set_ylabel("FPR")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/exp3_min_samples_split.png", dpi=150)
    plt.close(fig)


def run_min_samples_leaf_experiment():
    #Experiment 4: Compare min_samples_leaf values with max_depth=20 and gini
    X_train, X_val, y_train, y_val = load_processed_splits()
    leaf_values = [1, 5, 10, 25, 50, 100] #leaf values to be tested
    results = []

    for leaf in leaf_values:
        _, summary, _, _ = train_and_evaluate_dt(
            X_train, y_train, X_val, y_val,
            criterion="gini", max_depth=20, min_samples_leaf=leaf,
        )
        row = {
            "experiment_id": f"exp4_leaf_{leaf}",
            "phase": "Phase 7 - Exp 4",
            **summary,
            "notes": f"Compare min_samples_leaf={leaf} at max_depth=20",
        }
        log_experiment(row)
        results.append(summary)

    df = pd.DataFrame(results)
    cols = [
        "min_samples_leaf", "actual_depth", "n_leaves",
        "train_accuracy", "val_accuracy", "val_precision",
        "val_recall", "val_f1", "val_fpr", "val_pr_auc", "train_time_sec",
    ]
    print("\nExperiment 4 — min_samples_leaf Comparison (Validation):")
    print(df[cols].to_string(index=False))

    x_labels = [str(l) for l in df["min_samples_leaf"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(x_labels, df["train_accuracy"], marker="o", color="#6651A3", label="Train Accuracy")
    ax1.plot(x_labels, df["val_accuracy"], marker="o", color="#A58AC9",  label="Val Accuracy")
    ax1.plot(x_labels, df["val_f1"], marker="s",color="#398A9B", label="Val F1")
    ax1.set_title("Experiment 4: min_samples_leaf vs Accuracy & F1")
    ax1.set_xlabel("min_samples_leaf")
    ax1.set_ylabel("Score")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(x_labels, df["val_fpr"], marker="o", color="#C94C5A", label="Val FPR")
    ax2.set_title("Experiment 4: min_samples_leaf vs FPR")
    ax2.set_xlabel("min_samples_leaf")
    ax2.set_ylabel("FPR")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/exp4_min_samples_leaf.png", dpi=150)
    plt.close(fig)


def run_class_weight_experiment():
    #Experiment 5: Compare class_weight=None vs 'balanced' across max_depth values
    X_train, X_val, y_train, y_val = load_processed_splits()
    weights = [None, "balanced"] 
    depths = [10, 15, 20, None]
    results = []

    #comapring two class weight config across four different depths
    #see if class weighing behaves differently depending on tree depth
    for cw in weights:
        cw_label = "None" if cw is None else cw
        for d in depths:
            d_label = "None" if d is None else str(d)
            _, summary, _, _ = train_and_evaluate_dt(
                X_train, y_train, X_val, y_val,
                criterion="gini", max_depth=d, class_weight=cw, #ginig fixed from experiment 2
            )
            row = {
                "experiment_id": f"exp5_cw_{cw_label}_depth_{d_label}",
                "phase": "Phase 7 - Exp 5",
                **summary,
                "notes": f"Compare class_weight={cw_label}, max_depth={d_label}",
            }
            log_experiment(row)
            results.append(summary)

    df = pd.DataFrame(results)
    cols = [
        "class_weight", "max_depth", "actual_depth", "n_leaves",
        "val_accuracy", "val_precision", "val_recall",
        "val_f1", "val_fpr", "val_pr_auc", "train_time_sec",
    ]
    print("\nExperiment 5 — class_weight Comparison (Validation):")
    print(df[cols].to_string(index=False))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
    cw_colors = {"None": "#3b1123", "balanced": "#c25b87"}
    recall_colors = {"None": "#5b51ad", "balanced": "#9a74b8"}

    for cw_label, marker in [("None", "o"), ("balanced", "s")]:
        sub = df[df["class_weight"] == cw_label]
        x_labels = [str(x) for x in sub["max_depth"]]

        ax1.plot(x_labels, sub["val_f1"], marker=marker, color=cw_colors[cw_label], label=cw_label)
        ax2.plot(x_labels, sub["val_fpr"], marker=marker, color=cw_colors[cw_label], label=cw_label)
        ax3.plot(x_labels, sub["val_precision"], marker=marker, color=cw_colors[cw_label], label=f"{cw_label} Precision")
        ax3.plot(x_labels, sub["val_recall"], marker=marker, linestyle="--", color=recall_colors[cw_label], label=f"{cw_label} Recall")

    ax1.set_title("Experiment 5: class_weight vs Val F1")
    ax1.set_xlabel("max_depth")
    ax1.set_ylabel("Validation F1")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Experiment 5: class_weight vs Val FPR")
    ax2.set_xlabel("max_depth")
    ax2.set_ylabel("Validation FPR")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    #it helps understand the trade-off between correctly detecting attacks and avoiding false alarms
    ax3.set_title("Experiment 5: Precision vs Recall")
    ax3.set_xlabel("max_depth")
    ax3.set_ylabel("Score")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/exp5_class_weight.png", dpi=150)
    plt.close(fig)


def build_hyperparameter_comparison(
    log_path="experiments/experiment_log.csv", #all experiments results 1-5
    out_path="experiments/hyperparameter_comparison.csv", #the final comparison table
):
    #load the exoeriment log
    df = pd.read_csv(log_path, keep_default_na=False) #keep empty strings
    param_cols = ["criterion", "max_depth", "min_samples_split", "min_samples_leaf", "class_weight"]

    # Normalizing the values 
    for col in ["max_depth", "class_weight"]: 
        df[col] = df[col].replace({"": "None", "20.0": "20", "15.0": "15", "10.0": "10", "12.0": "12", "8.0": "8", "5.0": "5", "3.0": "3"}) #change to matching

    comp = df.drop_duplicates(subset=param_cols, keep="first").copy() #remove duplicate configurations
    #sort by validation F1-Score
    #if same F1-score use PR-AUC

    comp = comp.sort_values(by=["val_f1", "val_pr_auc"], ascending=False).reset_index(drop=True)#rank the unique configurations

    # Mark our selected final model
    is_final = ( #hyperparameters identified
        (comp["criterion"] == "gini")
        & (comp["max_depth"] == "20")
        & (comp["min_samples_split"].astype(str) == "2") #conert any values to stirng before comparing
        & (comp["min_samples_leaf"].astype(str) == "1")
        & (comp["class_weight"] == "None")
    )
    comp["selected_final"] = is_final #adds new coloumns called selected final

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out_path, index=False)

    show_cols = [ #coloumns to be displayed
        "experiment_id", "criterion", "max_depth", "min_samples_split",
        "min_samples_leaf", "class_weight", "val_f1", "val_precision",
        "val_recall", "val_fpr", "val_pr_auc", "selected_final",
    ]
    #select the required coloumns 
    #display only 10 rows
    #print table without row number
    print("\nTop 10 Unique Configurations (Ranked by Validation F1):")
    print(comp[show_cols].head(10).to_string(index=False))
    print(f"\nSaved comparison table to {out_path} ({len(comp)} unique configurations).")


def train_final_model():
    #Refit preprocessor and locked Decision Tree on 100% of official training data
    train_df, test_df = load_raw_data() #load official training data csv
    X_full_train, y_full_train, _ = split_features_and_targets(train_df)#all training feautres ,#all training labels,ignores attack categories
    #not used in training used for evaluation
    X_test_raw, y_test, cat_test = split_features_and_targets(test_df)#test feautres before preprocessing,actual labels which we will need to evaluate,detailed attack cateogires
    #refit the preprocessors
    numeric_cols = [c for c in X_full_train.columns if c not in CATEGORICAL_COLS]#identify numerical coloumns by selecting all coloumns 
    preprocessor = build_preprocessor(numeric_cols)#creates a new preporcessor using exisiting functions (one-hot encoding for categorial )

    X_train_arr = preprocessor.fit_transform(X_full_train)#learns preprocessing info from the full official training data 
    X_test_arr = preprocessor.transform(X_test_raw)#applies the same learned preprocessing to convert to numerical data 
    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train_final = pd.DataFrame(X_train_arr, columns=feature_names)#create dataframes 
    X_test_final = pd.DataFrame(X_test_arr, columns=feature_names)#transform the test data using the preprocessor already fitted on the full training data

    #create final decision tree
    final_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight=None,
        random_state=RANDOM_STATE,
    )
    
    #training the final model and measure training time 
    start_time = time.perf_counter()
    final_model.fit(X_train_final, y_full_train)
    final_train_time = time.perf_counter() - start_time

    Path("saved_model").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, "saved_model/preprocessor_final.joblib", compress=3)
    joblib.dump(final_model, "saved_model/final_dt_model.joblib", compress=3)
    (Path("data/processed") / "final_feature_names.txt").write_text(
        "\n".join(feature_names), encoding="utf-8"
    )
    joblib.dump(
        {
            "X_test": X_test_final,
            "y_test": y_test,
            "cat_test": cat_test,
            "feature_names": feature_names,
            "train_time_sec": round(final_train_time, 4),
            "actual_depth": int(final_model.get_depth()),
            "n_leaves": int(final_model.get_n_leaves()),
        },
        "data/processed/final_test_bundle.joblib",
        compress=3,
    )

    print("Final Decision Tree trained on full official training set:")
    print(f"  Full train shape:  {X_train_final.shape}")
    print(f"  Test bundle shape: {X_test_final.shape}")
    print(f"  Actual depth:      {final_model.get_depth()}")
    print(f"  Number of leaves:  {final_model.get_n_leaves()}")
    print(f"  Train time (sec):  {final_train_time:.4f}")
    print("  Saved: saved_model/final_dt_model.joblib & saved_model/preprocessor_final.joblib")


if __name__ == "__main__":
    train_final_model()
