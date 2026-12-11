"""Plot measured training wall time, CPU time, and sampled peak process memory."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from preprocessing import ROOT


def main():
    source = ROOT / "results" / "metrics" / "svm_comparison.csv"
    if not source.exists():
        raise FileNotFoundError("Run python src/train.py first.")
    df = pd.read_csv(source)
    required = ["experiment", "experiment_group", "training_seconds",
                "training_cpu_seconds", "peak_process_rss_mb"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns {missing}. Run the updated src/train.py to regenerate svm_comparison.csv."
        )
    out_dir = ROOT / "results" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    plots = [
        ("training_seconds", "Training wall time (seconds)", "training_time_comparison.png"),
        ("training_cpu_seconds", "Process CPU time (seconds)", "training_cpu_comparison.png"),
        ("peak_process_rss_mb", "Peak sampled process memory (MB)", "training_memory_comparison.png")
    ]
    for column, ylabel, filename in plots:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(df["experiment"], df[column])
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " by SVM experiment")
        ax.tick_params(axis="x", labelrotation=75)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=200)
        plt.close(fig)
        print(f"Saved: {out_dir / filename}")


if __name__ == "__main__":
    main()
