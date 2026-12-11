"""Permutation importance on validation data only; never uses official test rows."""
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, f1_score
from preprocessing import ROOT, prepare_split, make_preprocessor, RANDOM_STATE

def main():
    config_path = ROOT / "results" / "metrics" / "best_model_config.json"
    if not config_path.exists():
        raise FileNotFoundError("Run python src/train.py first to create best_model_config.json.")
    import json
    config = json.loads(config_path.read_text())
    X_train, X_val, y_train, y_val, _, _ = prepare_split()
    pipeline = Pipeline([
        ("preprocess", make_preprocessor(X_train)),
        ("model", LinearSVC(C=config["C"], class_weight=config["class_weight"],
                            random_state=RANDOM_STATE, max_iter=20000, dual="auto"))
    ])
    pipeline.fit(X_train, y_train)
    result = permutation_importance(
        pipeline, X_val, y_val,
        scoring=make_scorer(f1_score, pos_label=1, zero_division=0),
        n_repeats=5, random_state=RANDOM_STATE, n_jobs=1
    )
    importance = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    }).sort_values("importance_mean", ascending=False)
    out = ROOT / "results" / "metrics" / "permutation_importance.csv"
    importance.to_csv(out, index=False)
    print(importance.head(10).to_string(index=False))
    print(f"\nSaved: {out}")

if __name__ == "__main__":
    main()
