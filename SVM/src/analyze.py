"""Analyze attack-category recall using predictions created by evaluate.py."""
from pathlib import Path
import pandas as pd
from preprocessing import ROOT

def main():
    source = ROOT / "results" / "predictions" / "official_test_predictions.csv"
    if not source.exists():
        raise FileNotFoundError("Run python src/evaluate.py first.")
    df = pd.read_csv(source)
    df["attack_cat"] = df["attack_cat"].fillna("Unknown").astype(str).str.strip()
    attacks = df[df["actual_label"] == 1].copy()
    if attacks.empty:
        raise ValueError("No attack records were found in official test predictions.")
    result = attacks.groupby("attack_cat").agg(
        test_attack_records=("actual_label", "size"),
        detected_attacks=("predicted_label", "sum")
    ).reset_index()
    result["missed_attacks"] = result["test_attack_records"] - result["detected_attacks"]
    result["recall"] = result["detected_attacks"] / result["test_attack_records"]
    result = result.sort_values(["test_attack_records", "attack_cat"])
    out = ROOT / "results" / "metrics" / "per_category_recall.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved: {out}")

if __name__ == "__main__":
    main()
