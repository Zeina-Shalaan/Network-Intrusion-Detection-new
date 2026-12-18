"""
Create the report figures in Report/figures/ from the saved results.

Run from any folder:
    python Report/make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
DATA_PATH = PROJECT_DIR.parent / "data" / "raw" / "UNSW_NB15_training-set.csv"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Colours: one blue for single-series charts, fixed order for multi-series
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "axes.axisbelow": True,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# 1. Attack category distribution in the training set
if DATA_PATH.exists():
    train = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    counts = train["attack_cat"].astype(str).str.strip().value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(counts.index, counts.values, color=BLUE, height=0.6)
    for y, v in enumerate(counts.values):
        ax.text(v, y, f" {v:,}", va="center", color=TEXT, fontsize=10)
    ax.set_xlabel("Number of records")
    ax.set_title("Training set: records per category", loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.15)
    save(fig, "category_distribution.png")

# 2. Threshold tuning on the validation set
thr = pd.read_csv(RESULTS_DIR / "threshold_tuning_validation.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

for col, color in [("Precision", BLUE), ("Recall", ORANGE), ("F1", AQUA)]:
    ax1.plot(thr["Threshold"], thr[col], color=color, linewidth=2)
    ax1.text(thr["Threshold"].iloc[-1] + 0.01, thr[col].iloc[-1], col,
             color=TEXT, va="center", fontsize=10)
ax1.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
ax1.text(0.51, 0.885, "default and best\nthreshold (0.5)", color=MUTED, fontsize=9)
ax1.set_xlim(0, 1.1)
ax1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_xlabel("Threshold")
ax1.set_ylabel("Score")
ax1.set_title("Precision, recall and F1-score", loc="left")

for col, color, label in [("Missed_Attacks", ORANGE, "Missed attacks"),
                          ("False_Alarms", BLUE, "False alarms")]:
    ax2.plot(thr["Threshold"], thr[col], color=color, linewidth=2)
    ax2.text(thr["Threshold"].iloc[-1] + 0.01, thr[col].iloc[-1], label,
             color=TEXT, va="center", fontsize=10)
ax2.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
row = thr[thr["Threshold"] == 0.5].iloc[0]
# Mark the two error counts at the chosen threshold
ax2.plot([0.5, 0.5], [row["False_Alarms"], row["Missed_Attacks"]], "o",
         color=TEXT, markersize=8, markeredgecolor="white", markeredgewidth=2)
ax2.text(0.48, row["False_Alarms"], f"{int(row['False_Alarms'])} false alarms",
         ha="right", va="center", color=TEXT, fontsize=9)
ax2.text(0.48, 620, f"{int(row['Missed_Attacks'])} missed attacks", ha="right", va="center",
         color=TEXT, fontsize=9)
ax2.set_xlim(0, 1.2)
ax2.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax2.set_xlabel("Threshold")
ax2.set_ylabel("Number of validation records")
ax2.set_title("The trade-off between the two errors", loc="left")
save(fig, "threshold_tuning.png")

# 3. Built-in feature importance (top 10)
imp = pd.read_csv(RESULTS_DIR / "random_forest_feature_importance.csv")
imp.columns = [c.capitalize() for c in imp.columns]
top = imp.sort_values("Importance", ascending=False).head(10).iloc[::-1]
top["Feature"] = top["Feature"].str.replace(r"^(categorical|numerical)__", "", regex=True)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top["Feature"], top["Importance"], color=BLUE, height=0.6)
ax.set_xlabel("Importance (mean decrease in impurity)")
ax.set_title("Built-in feature importance: top 10", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "feature_importance_top10.png")

# 4. Permutation importance (top 10, with standard deviation)
perm = pd.read_csv(RESULTS_DIR / "random_forest_permutation_importance.csv")
perm.columns = ["Feature" if c.lower() == "feature" else c.title() for c in perm.columns]
top = perm.sort_values("Importance_Mean", ascending=False).head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top["Feature"], top["Importance_Mean"], xerr=top["Importance_Std"],
        color=BLUE, height=0.6, error_kw={"ecolor": MUTED, "capsize": 3})
ax.set_xlabel("Mean decrease in attack F1-score when shuffled")
ax.set_title("Permutation importance: top 10 (validation set)", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "permutation_importance_top10.png")

# 5. Per-category recall on the test set (dot plot, so the axis can start above 0)
cat = pd.read_csv(RESULTS_DIR / "final_test_per_category_recall.csv").sort_values("Recall", ascending=False)
labels = [f"{a} (n={n:,})" for a, n in zip(cat["attack_cat"], cat["Total_Attacks"])]
fig, ax = plt.subplots(figsize=(8, 5))
ax.hlines(labels, 0.88, cat["Recall"], color=GRID, linewidth=2)
ax.plot(cat["Recall"], labels, "o", color=BLUE, markersize=9)
for y, r in enumerate(cat["Recall"]):
    ax.text(r - 0.003, y + 0.3, f"{r:.2%}", ha="right", color=TEXT, fontsize=9)
ax.set_xlim(0.88, 1.005)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("Recall (share of attacks detected)")
ax.set_title("Official test set: recall per attack category", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "per_category_recall.png")
