#!/usr/bin/env python3
"""Round 5: Multi-seed ablation plot.

Generates a horizontal bar chart with error bars showing the
contribution of each RIPHAMMER component, averaged across all seeds.

Usage:
  python -I src/round5_plot_ablation_multiseed.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = "plot/round5"
CSV = "results/round5/corrected_ablation/corrected_ablation.csv"


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(CSV)
    n_seeds = df["seed"].nunique()

    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
    ).sort_values("MAE_mean", ascending=True)

    categories = {
        "Full model": ["Full_bw5_FS15_FrobKL"],
        "Bandwidth": ["bw=1_norm=True", "bw=2", "bw=3", "bw=10"],
        "Band normalization": ["bw=1_norm=False", "bw=5_norm=False"],
        "Feature selection": ["FS_5pct", "FS_30pct", "FS_50pct", "No_FS(100%)"],
        "Loss function": ["S1=KL_S2=KL", "S1=Frob_S2=Frob"],
        "Single stage": [
            "SingleStage_KL_bw5", "SingleStage_Frob_bw5",
            "SingleStage_KL_flat", "SingleStage_Frob_flat",
        ],
    }

    colors = {
        "Full model": "#2196F3",
        "Bandwidth": "#4CAF50",
        "Band normalization": "#F44336",
        "Feature selection": "#FF9800",
        "Loss function": "#9C27B0",
        "Single stage": "#795548",
    }

    fig, ax = plt.subplots(figsize=(12, 10))

    all_methods = []
    all_means = []
    all_stds = []
    all_colors = []

    for cat_name in categories:
        for method in categories[cat_name]:
            if method in summary.index:
                all_methods.append(method)
                all_means.append(summary.loc[method, "MAE_mean"])
                all_stds.append(summary.loc[method, "MAE_std"])
                all_colors.append(colors[cat_name])

    # Sort by MAE
    order = np.argsort(all_means)[::-1]
    methods_sorted = [all_methods[i] for i in order]
    means_sorted = [all_means[i] for i in order]
    stds_sorted = [all_stds[i] for i in order]
    colors_sorted = [all_colors[i] for i in order]

    y_pos = np.arange(len(methods_sorted))
    bars = ax.barh(y_pos, means_sorted, xerr=stds_sorted,
                   color=colors_sorted, alpha=0.8, capsize=3, height=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods_sorted, fontsize=9)
    ax.set_xlabel("MAE (mean ± std)", fontsize=12)
    ax.set_title(
        f"RIPHAMMER Component Ablation ({n_seeds}-seed average)",
        fontsize=14,
    )

    # Reference lines
    baseline_mae = summary.loc["Full_bw5_FS15_FrobKL", "MAE_mean"]
    ax.axvline(x=baseline_mae, color="blue", linestyle="--", alpha=0.5,
               label=f"Full model ({baseline_mae:.4f})")
    ax.axvline(x=0.031, color="red", linestyle=":", alpha=0.5,
               label="THUNDER R nrun=5 (0.031)")

    # Legend for categories
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[c], label=c) for c in categories]
    legend_elements.append(plt.Line2D([0], [0], color="blue", linestyle="--",
                                      label=f"Full model ({baseline_mae:.4f})"))
    legend_elements.append(plt.Line2D([0], [0], color="red", linestyle=":",
                                      label="THUNDER R nrun=5 (0.031)"))
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8)

    ax.invert_yaxis()
    plt.tight_layout()

    outpath = os.path.join(OUTDIR, "ablation_multiseed.png")
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    print(f"Saved to {outpath}")
    plt.close()


if __name__ == "__main__":
    main()
