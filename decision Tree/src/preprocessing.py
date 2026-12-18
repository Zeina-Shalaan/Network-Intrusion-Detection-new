from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

#define constants
#define them once instead of repeating the same values throughout the code.
RANDOM_STATE = 42 #controls the randomness of the split
VAL_SIZE = 0.20 #percentage of data to use for validation
CATEGORICAL_COLS = ["proto", "service", "state"] #These are the three categorical features we identified during EDA.
DROP_COLS = ["id", "label", "attack_cat"] #coloumns we dont want inside feautres


#load the raw data set
DEFAULT_RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

def load_raw_data(raw_dir=DEFAULT_RAW_DIR): #shows were the csv file is
    raw_path = Path(raw_dir) #create directory path convert path into obj
    train_df = pd.read_csv(raw_path / "UNSW_NB15_training-set.csv") #read csv file into pandas dataframe
    test_df = pd.read_csv(raw_path / "UNSW_NB15_testing-set.csv")#loads the testing data set

    #coverts the values in attack_cat into strings
    #removes unneccessary space in the beginning and the end of each string
    train_df["attack_cat"] = train_df["attack_cat"].astype(str).str.strip()
    test_df["attack_cat"] = test_df["attack_cat"].astype(str).str.strip()

#check for missing values
#return true if value is missing
#return false otherwise
#second .any() checking if there are missing values in any of the columns
    if train_df.isnull().any().any() or test_df.isnull().any().any():
        raise ValueError("Unexpected missing values found in raw data.")

    return train_df, test_df

#seperate featuures and targets 
def split_features_and_targets(df):
    #x: input, y: binary target, attack_cat: og attack cat
    y = df["label"].astype(int).reset_index(drop=True) #extract the binary target ensure it is an intger reset to start from zero
    #store attack category separately
    #label tells if normal or attack 
    #but attack_cat tells the type of attack
    attack_cat = df["attack_cat"].reset_index(drop=True) #extract attack categories 
    #extract input features
    #create our model inputs 
    X = df.drop(columns=DROP_COLS).reset_index(drop=True)
    return X, y, attack_cat


#divides the DF into training and test 
def make_train_val_split(train_df, val_size=VAL_SIZE, random_state=RANDOM_STATE):
    #call our funtion from earlier for x,y,and attack_cat
    X, y, attack_cat = split_features_and_targets(train_df)
    #divides the supplied data into random subsets
    #we want to split all 3 together 
    #never seperate a feature row from its correct label
    X_train, X_val, y_train, y_val, cat_train, cat_val = train_test_split(
        X,
        y,
        attack_cat,
        test_size=val_size, #20% of the data passed into this function go into x_val, y_val
        #attack_Cat used bec we want each seperate label
        stratify=attack_cat, #Maintaining approx the same category proportions in both 
        random_state=random_state,
    )
    return (
    X_train.reset_index(drop=True),  # Reset training features to start from zero
    X_val.reset_index(drop=True),    # Reset validation features to start from zero
    y_train.reset_index(drop=True),  # Reset training labels to match X_train
    y_val.reset_index(drop=True),    # Reset validation labels to match X_val
    cat_train.reset_index(drop=True), # Reset training attack categories 
    cat_val.reset_index(drop=True),   # Reset validation attack categories 
    )

#creates a preprocessing pipeline to handle each type feature

def build_preprocessor(numeric_cols, categorical_cols=CATEGORICAL_COLS): #gets a list of numericsl col,list of categorical
    #encode categorical features and leave the numerical features as they are 
    return ColumnTransformer(
        transformers=[
        #one-hotencoder converts it into sepearte binary coloumns 
        #if validation or test have a cateogry not in training transformer will show it as zero
        #return an array
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
            #leave numerical as they are
            ("num", "passthrough", numeric_cols),
        ],
        verbose_feature_names_out=False, #prevent the fun from adding transformation prefixes to feature names
    )


#applies preprocessing
#learn the cateogires from training data only 
def fit_and_transform_splits(X_train, X_val, X_test):#receives  training,testin,validation
    numeric_cols = [c for c in X_train.columns if c not in CATEGORICAL_COLS] #create a list of all coloumns non categorical
    preprocessor = build_preprocessor(numeric_cols) #call function 

   #only on test data to avoid data leakage
   #transform applies encoding
    X_train_arr = preprocessor.fit_transform(X_train) #learn cateogires in training data 
    X_val_arr = preprocessor.transform(X_val) #Applies the already fitted preprocessor to the validation data
    X_test_arr = preprocessor.transform(X_test) #same for test data

     #normal python list
    feature_names = preprocessor.get_feature_names_out().tolist()
    #covert the transfomred arrays into DF and assign correct names
    X_train_enc = pd.DataFrame(X_train_arr, columns=feature_names)
    X_val_enc = pd.DataFrame(X_val_arr, columns=feature_names)
    X_test_enc = pd.DataFrame(X_test_arr, columns=feature_names)

    #Encoded training features.
    #Encoded validation features.
    #Encoded testing features.
    #The fitted preprocessor itself.
    return X_train_enc, X_val_enc, X_test_enc, preprocessor


    #The encoded datasets.
    #The binary labels.
    #The detailed attack categories.
    #The feature names.
    #The fitted preprocessor.
def save_processed_outputs(
    X_train_enc,
    X_val_enc,
    X_test_enc,
    y_train,
    y_val,
    y_test,
    cat_train,
    cat_val,
    cat_test,
    preprocessor,
    processed_dir="data/processed",
    model_dir="saved_model",
):
 
    proc_path = Path(processed_dir)#create a path object for the processed data folder
    proc_path.mkdir(parents=True, exist_ok=True) #create folder if does not exist
    #does same thing for the saved model folder
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    payload = {
        "X_train": X_train_enc,  #Store encoded training features
        "X_val": X_val_enc,  #Store encoded validation features
        "X_test": X_test_enc,  #Store  encoded testing features
        "y_train": y_train,  #Store the binary training labels 
        "y_val": y_val,  #store the binary validation labels
        "y_test": y_test,   #Store the binary testing labels
        "cat_train": cat_train,  #Store detailed attack categories for training data
        "cat_val": cat_val,  # Store detailed attack categories for validation data
        "cat_test": cat_test,  # Store detailed attack categories for testing data
        "feature_names": X_train_enc.columns.tolist(),  #Store all encoded feature names as a Python list
    }
    # Save the entire dictionary into a compressed Joblib file
    joblib.dump(payload, proc_path / "processed_splits.joblib", compress=3)
    (proc_path / "feature_names.txt").write_text(
        "\n".join(X_train_enc.columns.tolist()),  #Put each feature name on a separate line
        encoding="utf-8"  # Specify UTF-8 text encoding to support different characters
    )

    # Save the fitted preprocessor so we can reuse the same encoding rules on new data later.
    joblib.dump(preprocessor, model_path / "preprocessor_dev.joblib", compress=3)


if __name__ == "__main__":
    train_df, test_df = load_raw_data()
    X_train, X_val, y_train, y_val, cat_train, cat_val = make_train_val_split(train_df)
    X_test, y_test, cat_test = split_features_and_targets(test_df)

    X_train_enc, X_val_enc, X_test_enc, preprocessor = fit_and_transform_splits(X_train, X_val, X_test)
    save_processed_outputs(
        X_train_enc, X_val_enc, X_test_enc,
        y_train, y_val, y_test,
        cat_train, cat_val, cat_test,
        preprocessor,
    )

    print("Encoded shapes:")
    print("  X_train_enc:", X_train_enc.shape)
    print("  X_val_enc:  ", X_val_enc.shape)
    print("  X_test_enc: ", X_test_enc.shape)
    print("Columns identical across splits:", list(X_train_enc.columns) == list(X_val_enc.columns) == list(X_test_enc.columns))
    print("Missing values after encoding:", int(X_train_enc.isnull().sum().sum() + X_val_enc.isnull().sum().sum() + X_test_enc.isnull().sum().sum()))
    print("Saved to data/processed/ and saved_model/")
