#Plot cross model RQ1–RQ3 comparison figures for UNSW-NB15 intrusion detection.
#Called automatically by comparison/build_comparison.py .
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_ORDER = ["Logistic Regression", "Decision Tree", "SVM", "Random Forest"]
MODEL_COLORS = {
    "Logistic Regression": "#4C0D15",
    "Decision Tree": "#9671B0",
    "SVM": "#214F31",
    "Random Forest": "#131838",
}


def _configure_style() -> None:
    #Apply consistent readable styling across all comparison figures
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def plot_rq1_metrics(comp_df: pd.DataFrame, plots_dir: Path) -> None:
    #Save grouped bar chart of RQ1 official test metrics across all 4 models.
    metrics = [
        ("Accuracy", "Accuracy"),
        ("Precision", "Precision"),
        ("Attack_Recall", "Attack Recall"),
        ("F1_Score", "F1-Score"),
        ("ROC_AUC", "ROC-AUC"),
        ("PR_AUC", "PR-AUC"),
    ]
    x = np.arange(len(metrics))
    width = 0.19
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, model_name in enumerate(MODEL_ORDER):
        row = comp_df.loc[comp_df["Model"] == model_name].iloc[0]
        vals = [row[col] for col, _ in metrics]
        bars = ax.bar(
            x + (i - 1.5) * width, vals, width,
            label=model_name, color=MODEL_COLORS[model_name],
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, val + 0.008,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0.65, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Test Performance Across Four Models (n = 82,332)")
    ax.legend(frameon=False, ncol=4, loc="upper center")
    fig.tight_layout()
    fig.savefig(plots_dir / "rq1_metrics_comparison.png", dpi=300)
    plt.close(fig)


def plot_rq1_tradeoff_and_time(comp_df: pd.DataFrame, plots_dir: Path) -> None:
    #Save Attack Recall vs. FPR trade-off scatter and training time comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for _, row in comp_df.iterrows():
        m = row["Model"]
        ax1.scatter(
            row["FPR"], row["Attack_Recall"], s=150,
            color=MODEL_COLORS[m], label=f"{m} (F1={row['F1_Score']:.3f})", zorder=4,
        )
        offset_y = -0.0065 if m == "SVM" else 0.004
        offset_x = -0.045 if m == "SVM" else 0.006
        ax1.annotate(
            f"{m}\n(FPR={row['FPR']:.1%}, Rec={row['Attack_Recall']:.1%})",
            (row["FPR"], row["Attack_Recall"]),
            xytext=(row["FPR"] + offset_x, row["Attack_Recall"] + offset_y),
            fontsize=8.5,
        )
    ax1.set_xlim(0.18, 0.46)
    ax1.set_ylim(0.915, 1.005)
    ax1.set_xlabel("False Positive Rate (Lower is Better)")
    ax1.set_ylabel("Attack Recall (Higher is Better)")
    ax1.set_title("Attack Detection vs. False Alarms")
    ax1.legend(loc="lower left", fontsize=8.5, frameon=False)

    y_pos = np.arange(len(MODEL_ORDER))
    times = [
        float(comp_df.loc[comp_df["Model"] == m, "Training_Time_Sec"].iloc[0])
        for m in MODEL_ORDER
    ]
    bars = ax2.barh(y_pos, times, color=[MODEL_COLORS[m] for m in MODEL_ORDER])
    for bar, t_val in zip(bars, times):
        ax2.text(
            t_val + 6, bar.get_y() + bar.get_height() / 2,
            f"{t_val:.2f} s", va="center", fontsize=9,
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(MODEL_ORDER)
    ax2.set_xlim(0, max(times) * 1.22)
    ax2.set_xlabel("Full-Training Fit Time (seconds, n = 175,341)")
    ax2.set_title("Model Training Time Comparison")
    fig.tight_layout()
    fig.savefig(plots_dir / "rq1_detection_vs_fpr_tradeoff.png", dpi=300)
    plt.close(fig)


def plot_rq1_roc_and_pr(verified: dict, plots_dir: Path) -> None:
    #Save combined ROC and Precision-Recall curves on the official test set
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for model_name in MODEL_ORDER:
        y_true = verified[model_name]["y_true"]
        scores = verified[model_name]["score"]
        fpr_v, tpr_v, _ = roc_curve(y_true, scores)
        ax1.plot(
            fpr_v, tpr_v, lw=2, color=MODEL_COLORS[model_name],
            label=f"{model_name} (AUC = {roc_auc_score(y_true, scores):.4f})",
        )
        prec_v, rec_v, _ = precision_recall_curve(y_true, scores)
        ax2.plot(
            rec_v, prec_v, lw=2, color=MODEL_COLORS[model_name],
            label=f"{model_name} (PR-AUC = {average_precision_score(y_true, scores):.4f})",
        )
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random Classifier")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Attack Recall)")
    ax1.set_title("Official Test set: ROC Curves")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=False)

    pos_rate = float(verified["Random Forest"]["y_true"].mean())
    ax2.axhline(
        pos_rate, color="black", ls="--", lw=1, alpha=0.6,
        label=f"Baseline Attack Rate ({pos_rate:.4f})",
    )
    ax2.set_xlabel("Attack Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Official Test set: Precision-Recall Curves")
    ax2.legend(loc="lower left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(plots_dir / "rq1_roc_and_pr_curves.png", dpi=300)
    plt.close(fig)


def plot_rq2_permutation(perm_df: pd.DataFrame, plots_dir: Path) -> None:
    #Save 2x2 Top10 validation Attack-F1 permutation importance chart
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    for ax, model_name in zip(axes.flat, MODEL_ORDER):
        sub = perm_df.loc[perm_df["Model"] == model_name].sort_values(
            "Importance_Mean", ascending=True
        )
        repeats = int(sub["N_Repeats"].iloc[0])
        ax.barh(
            sub["Feature"], sub["Importance_Mean"], xerr=sub["Importance_Std"],
            color=MODEL_COLORS[model_name], alpha=0.9, capsize=2.5,
        )
        ax.set_title(f"{model_name} (Validation Attack-F1, {repeats} repeats)")
        ax.set_xlabel("Mean Attack-F1 Drop When Permuted")
    fig.suptitle(
        "RQ2: Top-10 Feature Relevance by Validation Permutation Importance (UNSW-NB15)",
        fontsize=12.5, y=0.99,
    )
    fig.tight_layout()
    fig.savefig(plots_dir / "rq2_top10_permutation_importance.png", dpi=300)
    plt.close(fig)


def plot_rq3_category_recall(cat_df: pd.DataFrame, plots_dir: Path) -> None:
    #Save per-category attack recall chart ordered rarest to most frequent
    y_pos = np.arange(len(cat_df))
    bar_h = 0.19
    fig, ax = plt.subplots(figsize=(11, 6.2))
    col_pairs = [
        ("Logistic Regression", "LR_Recall"),
        ("Decision Tree", "DT_Recall"),
        ("SVM", "SVM_Recall"),
        ("Random Forest", "RF_Recall"),
    ]
    for i, (model_name, col) in enumerate(col_pairs):
        ax.barh(
            y_pos + (1.5 - i) * bar_h, cat_df[col], height=bar_h,
            color=MODEL_COLORS[model_name], label=model_name,
        )
    y_labels = [
        f"{r['Attack_Category']}\n(train={r['Train_Records']:,} | test={r['Test_Records']:,})"
        for _, r in cat_df.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.set_xlim(0.60, 1.03)
    ax.set_xlabel("Official Test Recall (Detected Attacks / Total Attacks in Category)")
    ax.set_title(
        "RQ3: Per-Category Attack Recall Across Models — Ordered Rarest to Most Frequent (UNSW-NB15)",
        pad=28,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(plots_dir / "rq3_rare_attack_category_recall.png", dpi=300)
    plt.close(fig)


def generate_all_plots(
    comp_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    verified: dict,
    plots_dir: Path,
) -> None:
    #Generate all five comparison PNG figures into plots_dir
    plots_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()
    plot_rq1_metrics(comp_df, plots_dir)
    plot_rq1_tradeoff_and_time(comp_df, plots_dir)
    plot_rq1_roc_and_pr(verified, plots_dir)
    plot_rq2_permutation(perm_df, plots_dir)
    plot_rq3_category_recall(cat_df, plots_dir)
