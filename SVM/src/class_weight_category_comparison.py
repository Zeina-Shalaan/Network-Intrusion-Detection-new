"""Compare None vs balanced class weights by attack category on validation data only.

This is a diagnostic comparison. It does not use the official test set and
must not be used to change model selection after official-test evaluation.
"""
from pathlib import Path
import json
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import recall_score
from preprocessing import ROOT, prepare_split, make_preprocessor, RANDOM_STATE
from resource_monitor import fit_with_resource_metrics


def main():
    X_train, X_val, y_train, y_val, _, cat_val = prepare_split()
    config_path = ROOT / "results" / "metrics" / "best_model_config.json"
    if not config_path.exists():
        raise FileNotFoundError("Run python src/train.py first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selected_c = float(config["C"])

    rows = []
    for weight in [None, "balanced"]:
        model = Pipeline([
            ("preprocess", make_preprocessor(X_train)),
            ("model", LinearSVC(C=selected_c, class_weight=weight,
                                random_state=RANDOM_STATE, max_iter=20000, dual="auto"))
        ])
        wall, cpu, peak_rss = fit_with_resource_metrics(model, X_train, y_train)
        predictions = model.predict(X_val)
        frame = pd.DataFrame({
            "actual_label": y_val.to_numpy(),
            "predicted_label": predictions,
            "attack_cat": cat_val.fillna("Unknown").astype(str).str.strip().to_numpy()
        })
        attacks = frame[frame["actual_label"] == 1]
        grouped = attacks.groupby("attack_cat")
        for category, group in grouped:
            recall = recall_score(group["actual_label"], group["predicted_label"], zero_division=0)
            detected = int(group["predicted_label"].sum())
            total = int(len(group))
            rows.append({
                "class_weight": "None" if weight is None else weight,
                "C": selected_c,
                "attack_cat": category,
                "validation_attack_records": total,
                "detected_attacks": detected,
                "missed_attacks": total - detected,
                "recall": float(recall),
                "training_seconds": wall,
                "training_cpu_seconds": cpu,
                "peak_process_rss_mb": peak_rss
            })

    result = pd.DataFrame(rows).sort_values(["attack_cat", "class_weight"])
    out_dir = ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "class_weight_category_comparison.csv"
    result.to_csv(out, index=False)

    wide = result.pivot(index="attack_cat", columns="class_weight", values="recall")
    if "None" in wide.columns and "balanced" in wide.columns:
        wide["balanced_minus_none_recall"] = wide["balanced"] - wide["None"]
        wide.to_csv(out_dir / "class_weight_category_recall_wide.csv")

    print(result.to_string(index=False))
    print(f"\nSaved: {out}")
    print("Validation-only comparison; do not use this result to retune against the official test set.")


if __name__ == "__main__":
    main()
