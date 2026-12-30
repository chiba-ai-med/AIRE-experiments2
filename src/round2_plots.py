#!/usr/bin/env python3
"""Round 2 plotting: generate all figures for the 7 experiments.

Usage:
  python -I src/round2_plots.py --results-dir results --plot-dir plot/round2
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.dpi": 150,
})


def plot_benchmark(results_dir, plot_dir):
    """§6: Computational benchmark plots."""
    path = os.path.join(results_dir, "scalability", "benchmark_results.csv")
    if not os.path.exists(path):
        print(f"  Skipping benchmark: {path} not found")
        return
    df = pd.read_csv(path)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Time vs features
    ax = axes[0]
    sub = df[df["vary"] == "n_features"]
    for method in sub["method"].unique():
        m = sub[sub["method"] == method]
        ax.plot(m["value"] / 1e6, m["time_s"], "o-", label=method, markersize=5)
    ax.set_xlabel("Features (millions)")
    ax.set_ylabel("Time (s)")
    ax.set_title("Time vs Feature Count")
    ax.legend(fontsize=8)

    # Memory vs features
    ax = axes[1]
    for method in sub["method"].unique():
        m = sub[sub["method"] == method]
        if m["peak_mem_mb"].max() > 0:
            ax.plot(m["value"] / 1e6, m["peak_mem_mb"], "o-", label=method, markersize=5)
    ax.set_xlabel("Features (millions)")
    ax.set_ylabel("Peak Memory (MB)")
    ax.set_title("Memory vs Feature Count")
    ax.legend(fontsize=8)

    # Time vs M
    ax = axes[2]
    sub = df[df["vary"] == "M_samples"]
    for method in sub["method"].unique():
        m = sub[sub["method"] == method]
        ax.plot(m["M"], m["time_s"], "o-", label=method, markersize=5)
    ax.set_xlabel("Number of Samples (M)")
    ax.set_ylabel("Time (s)")
    ax.set_title("Time vs Sample Count")
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(plot_dir, "benchmark_scalability.png")
    fig.savefig(out)
    plt.close()
    print(f"  [saved] {out}")


def plot_band_mechanism(results_dir, plot_dir):
    """§5: Band mechanism analysis plots."""
    mech_dir = os.path.join(results_dir, "band_mechanism")

    # Distance-band characteristics
    path = os.path.join(mech_dir, "distance_band_characteristics.csv")
    if os.path.exists(path):
        bdf = pd.read_csv(path)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        ax = axes[0, 0]
        ax.semilogy(bdf["distance"], bdf["mean_value"], "b-")
        ax.set_xlabel("Genomic distance (bins)")
        ax.set_ylabel("Mean contact value (log)")
        ax.set_title("Contact Decay with Distance")

        ax = axes[0, 1]
        ax.plot(bdf["distance"], bdf["col_sum_cv"], "r-")
        ax.set_xlabel("Genomic distance (bins)")
        ax.set_ylabel("Column-sum CV")
        ax.set_title("Sample Variability by Distance")

        ax = axes[1, 0]
        ax.plot(bdf["distance"], bdf["sparsity"], "g-")
        ax.set_xlabel("Genomic distance (bins)")
        ax.set_ylabel("Sparsity (fraction zeros)")
        ax.set_title("Sparsity by Distance")

        ax = axes[1, 1]
        ax.plot(bdf["distance"], bdf["n_features"], "k-")
        ax.set_xlabel("Genomic distance (bins)")
        ax.set_ylabel("Number of features")
        ax.set_title("Features per Distance Band")

        plt.tight_layout()
        out = os.path.join(plot_dir, "band_characteristics.png")
        fig.savefig(out)
        plt.close()
        print(f"  [saved] {out}")

    # Objective contribution
    path = os.path.join(mech_dir, "objective_contribution_by_band.csv")
    if os.path.exists(path):
        odf = pd.read_csv(path)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        ax = axes[0]
        ax.semilogy(odf["distance"], odf["signal_total"], "b-", label="Total signal ||X_d||²")
        ax.semilogy(odf["distance"], odf["frobenius_raw"], "r-", label="StdNMF error")
        ax.set_xlabel("Genomic distance (bins)")
        ax.set_ylabel("Frobenius norm")
        ax.set_title("Signal & Reconstruction Error by Distance")
        ax.legend()

        ax = axes[1]
        ax.plot(odf["distance"], odf["rel_error_raw"], "r-", label="StdNMF relative error")
        ax.set_xlabel("Genomic distance (bins)")
        ax.set_ylabel("Relative error (||error||² / ||signal||²)")
        ax.set_title("StdNMF focuses on near-distance features")
        ax.set_ylim(0, 0.001)
        ax.legend()

        plt.tight_layout()
        out = os.path.join(plot_dir, "objective_contribution.png")
        fig.savefig(out)
        plt.close()
        print(f"  [saved] {out}")

    # Distance-range NMF
    path = os.path.join(mech_dir, "distance_range_nmf.csv")
    if os.path.exists(path):
        rdf = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(8, 5))
        x = range(len(rdf))
        width = 0.35
        ax.bar([i - width/2 for i in x], rdf["stdnmf_MAE"], width, label="StdNMF", color="#4A90D9")
        ax.bar([i + width/2 for i in x], rdf["riphammer_MAE"], width, label="RIPHAMMER", color="#E06666")
        ax.set_xticks(list(x))
        ax.set_xticklabels(rdf["range"], rotation=30, ha="right")
        ax.set_ylabel("MAE")
        ax.set_title("Fraction MAE by Distance Range")
        ax.legend()
        plt.tight_layout()
        out = os.path.join(plot_dir, "distance_range_nmf.png")
        fig.savefig(out)
        plt.close()
        print(f"  [saved] {out}")

    # Leave-one-band-out
    path = os.path.join(mech_dir, "leave_one_band_out.csv")
    if os.path.exists(path):
        ldf = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ldf["left_out_distance"], ldf["MAE"], "ko-", markersize=3)
        ax.axhline(y=ldf[ldf["left_out_distance"] == -1]["MAE"].values[0]
                   if -1 in ldf["left_out_distance"].values else ldf["MAE"].median(),
                   color="r", linestyle="--", label="Baseline (all bands)")
        ax.set_xlabel("Left-out distance band")
        ax.set_ylabel("MAE")
        ax.set_title("Leave-One-Band-Out Analysis")
        ax.legend()
        plt.tight_layout()
        out = os.path.join(plot_dir, "leave_one_band_out.png")
        fig.savefig(out)
        plt.close()
        print(f"  [saved] {out}")


def plot_bandwidth_optimization(results_dir, plot_dir):
    """§4: Band width optimization."""
    path = os.path.join(results_dir, "band_width", "bandwidth_optimization.csv")
    if not os.path.exists(path):
        print(f"  Skipping bandwidth: {path} not found")
        return
    df = pd.read_csv(path)

    summary = df.groupby(["band_type", "band_width"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        r_mean=("mean_r", "mean"), r_std=("mean_r", "std"),
        n_bands=("n_bands", "first"),
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # MAE plot
    ax = axes[0]
    colors = {"linear": "#E06666", "log": "#6AA84F", "equal_count": "#674EA7", "none": "#999999"}
    markers = {"linear": "o", "log": "s", "equal_count": "D", "none": "x"}

    for bt in ["linear", "log", "equal_count"]:
        sub = summary[summary["band_type"] == bt].sort_values("n_bands")
        if len(sub) > 0:
            ax.errorbar(sub["n_bands"], sub["MAE_mean"], yerr=sub["MAE_std"],
                       fmt=f"{markers[bt]}-", color=colors[bt], label=bt, capsize=3, markersize=5)

    # StdNMF baseline
    sub_none = summary[summary["band_type"] == "none"]
    if len(sub_none) > 0:
        ax.axhline(sub_none["MAE_mean"].values[0], color=colors["none"],
                   linestyle="--", label="StdNMF (no bands)")

    ax.set_xlabel("Number of Distance Bands")
    ax.set_ylabel("MAE")
    ax.set_title("Band Width Optimization: MAE")
    ax.legend()

    # Correlation plot
    ax = axes[1]
    for bt in ["linear", "log", "equal_count"]:
        sub = summary[summary["band_type"] == bt].sort_values("n_bands")
        if len(sub) > 0:
            ax.errorbar(sub["n_bands"], sub["r_mean"], yerr=sub["r_std"],
                       fmt=f"{markers[bt]}-", color=colors[bt], label=bt, capsize=3, markersize=5)
    if len(sub_none) > 0:
        ax.axhline(sub_none["r_mean"].values[0], color=colors["none"],
                   linestyle="--", label="StdNMF (no bands)")

    ax.set_xlabel("Number of Distance Bands")
    ax.set_ylabel("Mean Pearson r")
    ax.set_title("Band Width Optimization: Correlation")
    ax.legend()

    plt.tight_layout()
    out = os.path.join(plot_dir, "bandwidth_optimization.png")
    fig.savefig(out)
    plt.close()
    print(f"  [saved] {out}")


def plot_reffree_comparison(results_dir, plot_dir):
    """§1: Reference-free comparison."""
    path = os.path.join(results_dir, "reference_free", "reffree_comparison.csv")
    if not os.path.exists(path):
        print(f"  Skipping reffree: {path} not found")
        return
    df = pd.read_csv(path)

    # Merge THUNDER results if available
    thunder_path = os.path.join(results_dir, "reference_free_thunder", "reffree_comparison.csv")
    if os.path.exists(thunder_path):
        df_t = pd.read_csv(thunder_path)
        thunder_rows = df_t[df_t["method"] == "THUNDER"]
        if len(thunder_rows) > 0:
            df = pd.concat([df, thunder_rows], ignore_index=True)

    summary = df.groupby(["method", "M", "alpha"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"), r_std=("mean_pearson_r", "std"),
    ).reset_index()

    methods = df["method"].unique()
    alphas = sorted(df["alpha"].unique())
    colors = {"RIPHAMMER": "#E06666", "StdNMF": "#4A90D9", "THUNDER": "#6AA84F"}
    linestyles = {0.5: "--", 1.0: "-", 5.0: ":"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for metric, ylabel, ax_idx in [("MAE_mean", "MAE", 0), ("r_mean", "Mean Pearson r", 1)]:
        ax = axes[ax_idx]
        for method in methods:
            for alpha in alphas:
                sub = summary[(summary["method"] == method) & (summary["alpha"] == alpha)]
                sub = sub.sort_values("M")
                if len(sub) > 0:
                    std_col = "MAE_std" if metric == "MAE_mean" else "r_std"
                    ax.errorbar(sub["M"], sub[metric], yerr=sub[std_col],
                               fmt="o-", color=colors.get(method, "gray"),
                               linestyle=linestyles.get(alpha, "-"),
                               label=f"{method} α={alpha}", capsize=3, markersize=4)
        ax.set_xlabel("Number of Mixtures (M)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Reference-free: {ylabel}")
        ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    out = os.path.join(plot_dir, "reffree_comparison.png")
    fig.savefig(out)
    plt.close()
    print(f"  [saved] {out}")


def plot_purefree_reconstruction(results_dir, plot_dir):
    """§2: Pure-sample-free reconstruction."""
    path = os.path.join(results_dir, "contact_reconstruction", "purefree_reconstruction.csv")
    if not os.path.exists(path):
        print(f"  Skipping purefree: {path} not found")
        return
    df = pd.read_csv(path)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for i, (metric, ylabel) in enumerate([
        ("insul_r", "Insulation Score r"),
        ("tad_f1", "TAD Boundary F1"),
        ("contact_r", "Contact-level r"),
    ]):
        ax = axes[i]
        conditions = df["condition"].unique()
        methods_in_cond = df.groupby("condition")["method"].first()

        vals = []
        labels = []
        for cond in ["with_pure", "reffree", "mean_map"]:
            sub = df[df["condition"] == cond]
            if len(sub) == 0:
                continue
            if cond == "reffree":
                for method in sub["method"].unique():
                    msub = sub[sub["method"] == method]
                    vals.append(msub[metric].values)
                    labels.append(f"{cond}\n{method}")
            else:
                vals.append(sub[metric].values)
                labels.append(f"{sub['method'].iloc[0]}")

        bp = ax.boxplot(vals, patch_artist=True)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)

    plt.tight_layout()
    out = os.path.join(plot_dir, "purefree_reconstruction.png")
    fig.savefig(out)
    plt.close()
    print(f"  [saved] {out}")


def plot_cell_split(results_dir, plot_dir):
    """§3: Cell-level split validation."""
    cs_dir = os.path.join(results_dir, "cell_split")
    csvs = [f for f in os.listdir(cs_dir) if f.startswith("cell_split_") and f.endswith(".csv")] if os.path.isdir(cs_dir) else []
    if not csvs:
        print(f"  Skipping cell_split: no results in {cs_dir}")
        return

    all_dfs = []
    for f in csvs:
        df = pd.read_csv(os.path.join(cs_dir, f))
        df["dataset"] = f.replace("cell_split_", "").replace(".csv", "")
        all_dfs.append(df)
    df = pd.concat(all_dfs, ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, metric in enumerate(["insul_r", "tad_f1", "contact_r"]):
        ax = axes[i]
        for grp, color in [("A_same", "#4A90D9"), ("B_independent", "#E06666")]:
            sub = df[df["eval_group"] == grp]
            if len(sub) > 0:
                vals = sub[metric].dropna().values
                ax.bar(grp.replace("_", "\n"), np.mean(vals) if len(vals) > 0 else 0, color=color,
                       yerr=np.std(vals) if len(vals) > 1 else 0, capsize=5, label=grp)
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.set_ylim(0, 1.05)
    axes[0].legend()
    plt.suptitle("Cell-level Split: Same vs Independent Evaluation", fontsize=12)
    plt.tight_layout()
    out = os.path.join(plot_dir, "cell_split_validation.png")
    fig.savefig(out)
    plt.close()
    print(f"  [saved] {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--plot-dir", default="plot/round2")
    args = parser.parse_args()

    os.makedirs(args.plot_dir, exist_ok=True)
    print("=== Round 2 Plots ===")

    plot_benchmark(args.results_dir, args.plot_dir)
    plot_band_mechanism(args.results_dir, args.plot_dir)
    plot_bandwidth_optimization(args.results_dir, args.plot_dir)
    plot_reffree_comparison(args.results_dir, args.plot_dir)
    plot_purefree_reconstruction(args.results_dir, args.plot_dir)
    plot_cell_split(args.results_dir, args.plot_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
