#!/usr/bin/env python3
"""Round 5 Phase 2 plots: Band consensus, Chr consensus, Consensus FS,
Multi-ensemble, Noise robustness, and THUNDER R comparison.

Usage:
  python -I src/round5_plot_phase2.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOTDIR = "plot/round5"
RESULTDIR = "results/round5"


def fig_band_consensus():
    csv = os.path.join(RESULTDIR, "band_consensus", "band_consensus.csv")
    if not os.path.exists(csv):
        print("  Skipping band_consensus: no data", flush=True)
        return
    df = pd.read_csv(csv)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    methods = df["method"].unique()
    seeds = sorted(df["seed"].unique())

    ax = axes[0]
    for m in methods:
        sub = df[df.method == m].set_index("seed").reindex(seeds)
        ax.plot(range(len(seeds)), sub["MAE"].values, "o-", label=m, markersize=6)
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title("Band Consensus: MAE by seed")
    ax.legend(fontsize=8)

    ax = axes[1]
    summary = df.groupby("method")["MAE"].agg(["mean", "std"]).sort_values("mean")
    colors = ["#2ecc71" if "Standard" in m else "#e74c3c" for m in summary.index]
    ax.barh(range(len(summary)), summary["mean"], xerr=summary["std"],
            color=colors, capsize=4)
    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(summary.index, fontsize=9)
    ax.set_xlabel("MAE (mean ± std)")
    ax.set_title("Band Consensus: per-band NMF fails\n(shared-H is essential)")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "band_consensus.png"), dpi=150)
    plt.close()
    print("  band_consensus.png saved", flush=True)


def fig_chr_consensus():
    csv = os.path.join(RESULTDIR, "chr_consensus", "chr_consensus.csv")
    if not os.path.exists(csv):
        print("  Skipping chr_consensus: no data", flush=True)
        return
    df = pd.read_csv(csv)

    methods = sorted(df["method"].unique())
    seeds = sorted(df["seed"].unique())
    n_seeds = len(seeds)
    n_methods = len(methods)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    x = np.arange(n_seeds)
    width = 0.8 / n_methods
    colors = ["#2ecc71", "#3498db", "#e67e22", "#9b59b6"]
    for i, m in enumerate(methods):
        sub = df[df.method == m].set_index("seed").reindex(seeds)
        ax.bar(x + i * width, sub["MAE"].values, width, label=m,
               color=colors[i % len(colors)])
    ax.set_xticks(x + width * (n_methods - 1) / 2)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title("Chromosome Consensus: MAE by seed")
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[1]
    pivot = df.pivot(index="seed", columns="method", values="MAE")
    for m in methods:
        if m != "Standard_C3":
            diff = (pivot[m] - pivot["Standard_C3"]) / pivot["Standard_C3"] * 100
            ax.bar(range(len(diff)), diff, alpha=0.7, label=m)
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels(seeds)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Relative MAE change vs Standard (%)")
    ax.set_title("Chr Consensus: improvement is seed-dependent")
    ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "chr_consensus.png"), dpi=150)
    plt.close()
    print("  chr_consensus.png saved", flush=True)


def fig_consensus_fs():
    csv = os.path.join(RESULTDIR, "consensus_fs", "consensus_fs.csv")
    if not os.path.exists(csv):
        print("  Skipping consensus_fs: no data", flush=True)
        return
    df = pd.read_csv(csv)

    methods = sorted(df["method"].unique())
    seeds = sorted(df["seed"].unique())

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(seeds))
    width = 0.25
    colors = ["#2ecc71", "#e74c3c", "#e67e22"]
    for i, m in enumerate(methods):
        sub = df[df.method == m].set_index("seed").reindex(seeds)
        ax.bar(x + i * width, sub["MAE"].values, width, label=m,
               color=colors[i % len(colors)])
    ax.set_xticks(x + width)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title("Consensus Feature Selection:\nindependent FS per restart is best")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "consensus_fs.png"), dpi=150)
    plt.close()
    print("  consensus_fs.png saved", flush=True)


def fig_noise_robustness():
    csv = os.path.join(RESULTDIR, "noise_robustness", "noise_robustness.csv")
    if not os.path.exists(csv):
        print("  Skipping noise_robustness: no data", flush=True)
        return
    df = pd.read_csv(csv)
    if len(df) < 5:
        print("  Skipping noise_robustness: not enough data yet", flush=True)
        return

    methods = sorted(df["method"].unique())
    noise_types = [nt for nt in ["poisson", "gaussian", "zero_inflation"]
                   if nt in df["noise_type"].values]
    if not noise_types:
        print("  Skipping noise_robustness: no noise data yet", flush=True)
        return

    n_seeds = df["seed"].nunique()
    fig, axes = plt.subplots(1, len(noise_types), figsize=(6 * len(noise_types), 5))
    if len(noise_types) == 1:
        axes = [axes]

    label_map = {
        "poisson": {0.0: "none", 100.0: "100", 10.0: "10", 1.0: "1"},
        "gaussian": {0.0: "none", 30.0: "30dB", 20.0: "20dB", 10.0: "10dB"},
        "zero_inflation": {0.0: "none", 0.1: "10%", 0.3: "30%", 0.5: "50%"},
    }
    xlabel_map = {
        "poisson": "Scale (lower = more noise)",
        "gaussian": "SNR (lower = more noise)",
        "zero_inflation": "Dropout rate",
    }

    for idx, ntype in enumerate(noise_types):
        ax = axes[idx]
        sub_none = df[df.noise_type == "none"]
        sub_noise = df[df.noise_type == ntype]
        combined = pd.concat([sub_none, sub_noise])

        for m in methods:
            msub = combined[combined.method == m]
            grouped = msub.groupby("noise_level")["MAE"]
            means = grouped.mean().sort_index()
            stds = grouped.std().sort_index().fillna(0)
            labels = [label_map.get(ntype, {}).get(lv, str(lv)) for lv in means.index]
            ax.plot(range(len(means)), means.values, "o-", label=m, markersize=5)
            if n_seeds >= 3:
                ax.fill_between(range(len(means)),
                                means.values - stds.values,
                                means.values + stds.values, alpha=0.15)
            ax.set_xticks(range(len(means)))
            ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel(xlabel_map.get(ntype, ntype))
        ax.set_ylabel("MAE")
        ax.set_title(f"Noise type: {ntype}")
        ax.legend(fontsize=7)

    plt.suptitle(f"Noise Robustness ({n_seeds} seeds)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "noise_robustness.png"), dpi=150)
    plt.close()
    print("  noise_robustness.png saved", flush=True)


def fig_multi_ensemble():
    csv = os.path.join(RESULTDIR, "multi_ensemble", "multi_ensemble.csv")
    if not os.path.exists(csv):
        print("  Skipping multi_ensemble: no data", flush=True)
        return
    df = pd.read_csv(csv)
    if len(df) < 6:
        print("  Skipping multi_ensemble: not enough data", flush=True)
        return

    seeds = sorted(df["seed"].unique())
    individuals = ["A_bw5_FrobKL", "B_bw10_FrobKL", "C_KL_bw5_single", "D_bw5_KLKL"]
    ensembles = ["Ensemble_all", "Ensemble_AB"]
    all_methods = individuals + ensembles

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    x = np.arange(len(seeds))
    width = 0.8 / len(all_methods)
    colors_ind = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]
    colors_ens = ["#e74c3c", "#c0392b"]
    for i, m in enumerate(all_methods):
        sub = df[df.method == m].set_index("seed").reindex(seeds)
        c = colors_ind[i] if i < 4 else colors_ens[i - 4]
        lw = 2 if m.startswith("Ensemble") else 0
        ax.bar(x + i * width, sub["MAE"].values, width, label=m, color=c,
               edgecolor="black" if lw else "none", linewidth=lw)
    ax.set_xticks(x + width * (len(all_methods) - 1) / 2)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title("Multi-Model Ensemble: MAE per seed")
    ax.legend(fontsize=6, ncol=2)

    ax = axes[1]
    summary = df.groupby("method")["MAE"].agg(["mean", "std"]).reindex(all_methods)
    colors = colors_ind + colors_ens
    ax.barh(range(len(summary)), summary["mean"], xerr=summary["std"],
            color=colors, capsize=4)
    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(summary.index, fontsize=8)
    ax.set_xlabel("MAE (mean ± std)")
    ax.set_title(f"Summary ({len(seeds)} seeds)")

    ax = axes[2]
    ens_all = df[df.method == "Ensemble_all"].set_index("seed")["MAE"]
    config_a = df[df.method == "A_bw5_FrobKL"].set_index("seed")["MAE"]
    imp = (config_a - ens_all) / config_a * 100
    ax.bar(range(len(seeds)), imp.reindex(seeds).values, color="#e74c3c")
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels(seeds)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Improvement (%)")
    ax.set_title("Ensemble_all vs Standard (Config A)")

    plt.suptitle(f"Multi-Model Ensemble ({len(seeds)} seeds)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "multi_ensemble.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  multi_ensemble.png saved", flush=True)


def fig_thunder_comparison():
    csv = os.path.join(RESULTDIR, "thunder_official", "thunder_r_fullgenome.csv")
    if not os.path.exists(csv):
        print("  Skipping thunder_comparison: no data", flush=True)
        return
    df = pd.read_csv(csv)
    if len(df) < 2:
        print("  Skipping thunder_comparison: not enough data", flush=True)
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    for m in df["method"].unique():
        sub = df[df.method == m].sort_values("seed")
        ax.plot(sub["seed"], sub["MAE"], "o-", label=m, markersize=6)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title("THUNDER R: MAE across seeds\n(nrun=5 often worse than nrun=1)")
    ax.legend(fontsize=8)

    ax = axes[1]
    for m in df["method"].unique():
        sub = df[df.method == m].sort_values("seed")
        ax.plot(sub["seed"], sub["elapsed_seconds"], "o-", label=m, markersize=6)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Time (seconds)")
    ax.set_title("THUNDER R: Computation time")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "thunder_r_comparison.png"), dpi=150)
    plt.close()
    print("  thunder_r_comparison.png saved", flush=True)


def fig_final_test():
    csv = os.path.join(RESULTDIR, "final_test", "final_test.csv")
    if not os.path.exists(csv):
        print("  Skipping final_test: no data", flush=True)
        return
    df = pd.read_csv(csv)
    if len(df) < 4:
        print("  Skipping final_test: not enough data", flush=True)
        return

    c3 = df[df.method == "RIPHAMMER_C3"].sort_values("seed").reset_index(drop=True)
    c4 = df[df.method == "RIPHAMMER_C4"].sort_values("seed").reset_index(drop=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    ax.bar(np.arange(len(c3)) - 0.15, c3.MAE, 0.3, label="C3", color="#2196F3")
    ax.bar(np.arange(len(c4)) + 0.15, c4.MAE, 0.3, label="C4", color="#4CAF50")
    ax.axhline(0.030, color="red", ls="--", lw=1, label="Target (0.030)")
    ax.set_xticks(np.arange(len(c3)))
    ax.set_xticklabels([str(int(s)) for s in c3.seed], rotation=45, fontsize=7)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title(f"Final test MAE per seed (n={len(c3)})")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.hist(c3.MAE, bins=max(5, len(c3) // 3), alpha=0.7, label="C3", color="#2196F3")
    ax.hist(c4.MAE, bins=max(5, len(c4) // 3), alpha=0.7, label="C4", color="#4CAF50")
    ax.axvline(0.030, color="red", ls="--", lw=1, label="Target")
    ax.axvline(c3.MAE.mean(), color="#2196F3", ls=":", lw=2, label=f"C3 mean={c3.MAE.mean():.3f}")
    ax.set_xlabel("MAE")
    ax.set_ylabel("Count")
    ax.set_title("MAE distribution")
    ax.legend(fontsize=8)

    ax = axes[2]
    running_mean = c3.MAE.expanding().mean()
    running_std = c3.MAE.expanding().std().fillna(0)
    ax.plot(range(1, len(running_mean) + 1), running_mean, "o-", color="#2196F3", label="C3 running mean")
    ax.fill_between(range(1, len(running_mean) + 1),
                    running_mean - running_std, running_mean + running_std,
                    alpha=0.2, color="#2196F3")
    ax.axhline(0.030, color="red", ls="--", lw=1, label="Target")
    ax.set_xlabel("Number of seeds")
    ax.set_ylabel("Running mean MAE")
    ax.set_title("Convergence of running mean")
    ax.legend(fontsize=8)

    plt.suptitle(f"Round 5 Final Test (seeds 20000-39000, n={len(c3)})", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "final_test.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  final_test.png saved", flush=True)


def main():
    os.makedirs(PLOTDIR, exist_ok=True)
    print("Generating Round 5 Phase 2 plots...", flush=True)
    fig_band_consensus()
    fig_chr_consensus()
    fig_consensus_fs()
    fig_noise_robustness()
    fig_multi_ensemble()
    fig_thunder_comparison()
    fig_final_test()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
