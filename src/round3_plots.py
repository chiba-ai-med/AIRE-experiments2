#!/usr/bin/env python3
"""Round 3: Generate all plots for algorithm development results.

Usage:
  python -I src/round3_plots.py --results-dir results/round3 --plot-dir plot/round3
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def plot_screening_summary(df, outdir):
    """Bar chart of chr19 screening results."""
    fig, ax = plt.subplots(figsize=(14, 8))

    # Sort by MAE
    df_sorted = df.sort_values("MAE_mean")
    # Filter out Anchor (unrealistic) and failed methods
    df_plot = df_sorted[
        ~df_sorted.index.str.startswith("Anchor_nn") &
        ~df_sorted.index.str.startswith("FS_ent+KL_5") &
        ~df_sorted.index.str.startswith("FS_entropy_5")
    ].head(25)

    colors = []
    for m in df_plot.index:
        if m.startswith("T0") or m.startswith("T3"):
            colors.append("#e74c3c")  # THUNDER variants: red
        elif m.startswith("RB") or m == "RIPHAMMER":
            colors.append("#3498db")  # RIPHAMMER: blue
        elif m.startswith("R0") or m == "StdNMF":
            colors.append("#95a5a6")  # Baselines: grey
        elif "FS" in m or "ent" in m:
            colors.append("#2ecc71")  # Feature selection: green
        elif "KL" in m or "β" in m:
            colors.append("#9b59b6")  # KL/beta: purple
        elif m.startswith("T"):
            colors.append("#e67e22")  # Other THUNDER: orange
        elif m.startswith("R"):
            colors.append("#1abc9c")  # Hybrids: teal
        else:
            colors.append("#34495e")  # Other: dark

    bars = ax.barh(range(len(df_plot)), df_plot["MAE_mean"], xerr=df_plot["MAE_std"],
                   color=colors, edgecolor="white", linewidth=0.5, capsize=3)
    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels(df_plot.index, fontsize=9)
    ax.set_xlabel("MAE (lower is better)", fontsize=12)
    ax.set_title("Round 3 Screening: chr19, 5 repeats, M=20, α=1.0", fontsize=14)
    ax.invert_yaxis()
    ax.axvline(x=0.033, color="red", linestyle="--", linewidth=1.5,
               label="THUNDER R (Round 2 ref: MAE=0.033)")
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    path = os.path.join(outdir, "screening_chr19_summary.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")
    return path


def plot_fullgenome_validation(df, outdir):
    """Box plot of full-genome validation results."""
    fig, ax = plt.subplots(figsize=(10, 6))

    methods_order = df.groupby("method")["MAE"].mean().sort_values().index.tolist()
    data = [df[df["method"] == m]["MAE"].values for m in methods_order]

    bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.6)

    colors_map = {
        "StdNMF": "#95a5a6", "RIPHAMMER": "#3498db",
        "KL_multiband": "#9b59b6", "THUNDER_py": "#e74c3c",
        "THUNDER_R": "#c0392b",
        "FS_ent+KL_15pct": "#27ae60", "FS_ent+KL_30pct": "#2ecc71",
    }
    for patch, method in zip(bp["boxes"], methods_order):
        patch.set_facecolor(colors_map.get(method, "#34495e"))
        patch.set_alpha(0.8)

    ax.set_xticklabels(methods_order, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("MAE", fontsize=12)
    ax.set_title("Full-Genome Validation (1.2M features, validation seeds)", fontsize=14)
    ax.axhline(y=0.033, color="red", linestyle="--", linewidth=1.5,
               label="THUNDER R (Round 2 ref)")
    ax.legend(fontsize=10)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    path = os.path.join(outdir, "fullgenome_validation.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")
    return path


def plot_robustness(df, outdir):
    """Multi-panel robustness comparison."""
    conditions = [c for c in df["condition"].unique() if "K_mismatch" not in c]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
    axes = axes.flatten()

    colors_map = {
        "StdNMF": "#95a5a6", "RIPHAMMER": "#3498db",
        "KL_multiband": "#9b59b6", "THUNDER_py": "#e74c3c",
        "FS_ent+KL_15pct": "#27ae60", "FS_ent+KL_30pct": "#2ecc71",
        "Anchor_nn10": "#f39c12",
    }

    for idx, cond in enumerate(conditions[:6]):
        ax = axes[idx]
        sub = df[df["condition"] == cond]
        methods = sub.groupby("method")["MAE"].mean().sort_values().index.tolist()
        data = [sub[sub["method"] == m]["MAE"].values for m in methods]

        bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.6)
        for patch, method in zip(bp["boxes"], methods):
            patch.set_facecolor(colors_map.get(method, "#34495e"))
            patch.set_alpha(0.8)

        ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=7)
        ax.set_title(cond.replace("_", " "), fontsize=10)
        if idx % 3 == 0:
            ax.set_ylabel("MAE", fontsize=10)
        ax.axhline(y=0.033, color="red", linestyle="--", linewidth=1, alpha=0.7)

    # Hide unused axes
    for idx in range(len(conditions), 6):
        axes[idx].set_visible(False)

    fig.suptitle("Robustness: Alpha, Noise, Rare Cell Type (chr19)", fontsize=14)
    plt.tight_layout()
    path = os.path.join(outdir, "robustness_comparison.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")
    return path


def plot_method_comparison_table(screening_df, fullgenome_df, outdir):
    """Generate a summary comparison table as a figure."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")

    if fullgenome_df is not None and len(fullgenome_df) > 0:
        summary = fullgenome_df.groupby("method").agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            r_mean=("mean_pearson_r", "mean"),
        ).sort_values("MAE_mean")
    else:
        summary = screening_df[["MAE_mean", "MAE_std", "r_mean"]].head(10)

    rows = []
    for method in summary.index:
        mae = summary.loc[method, "MAE_mean"]
        std = summary.loc[method, "MAE_std"]
        r = summary.loc[method, "r_mean"]
        vs_thunder = ""
        if mae < 0.033:
            vs_thunder = f"↑{(1-mae/0.033)*100:.0f}%"
        elif mae > 0.033:
            vs_thunder = f"↓{(mae/0.033-1)*100:.0f}%"
        rows.append([method, f"{mae:.4f}±{std:.4f}", f"{r:.4f}", vs_thunder])

    table = ax.table(
        cellText=rows,
        colLabels=["Method", "MAE (mean±std)", "Pearson r", "vs THUNDER"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    # Color cells
    for i, row in enumerate(rows):
        mae = float(row[1].split("±")[0])
        if mae < 0.033:
            table[i+1, 1].set_facecolor("#d5f5e3")
        elif mae > 0.1:
            table[i+1, 1].set_facecolor("#fadbd8")

    ax.set_title("Method Comparison Summary", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    path = os.path.join(outdir, "method_comparison_table.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/round3")
    parser.add_argument("--plot-dir", default="plot/round3")
    args = parser.parse_args()

    os.makedirs(args.plot_dir, exist_ok=True)

    # Screening
    screening_path = os.path.join(args.results_dir, "screening_chr19.csv")
    if os.path.exists(screening_path):
        print("Generating screening plots...")
        raw = pd.read_csv(screening_path)
        df = raw.groupby("method").agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            r_mean=("mean_pearson_r", "mean"),
            time_mean=("elapsed_seconds", "mean"),
        ).sort_values("MAE_mean")
        plot_screening_summary(df, args.plot_dir)

    # Full-genome validation
    fg_path = os.path.join(args.results_dir, "fullgenome_validation.csv")
    fg_df = None
    if os.path.exists(fg_path):
        print("Generating full-genome validation plots...")
        fg_df = pd.read_csv(fg_path)
        if len(fg_df) > 0:
            plot_fullgenome_validation(fg_df, args.plot_dir)

    # Robustness
    rob_path = os.path.join(args.results_dir, "robustness_results.csv")
    if os.path.exists(rob_path):
        print("Generating robustness plots...")
        rob_df = pd.read_csv(rob_path)
        if len(rob_df) > 0:
            plot_robustness(rob_df, args.plot_dir)

    # Summary table
    if os.path.exists(screening_path):
        raw = pd.read_csv(screening_path)
        screening_df = raw.groupby("method").agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            r_mean=("mean_pearson_r", "mean"),
        ).sort_values("MAE_mean")
        plot_method_comparison_table(screening_df, fg_df, args.plot_dir)

    print("\nAll plots generated.")


if __name__ == "__main__":
    main()
