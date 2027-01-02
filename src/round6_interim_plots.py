#!/usr/bin/env python3
"""Round 6: Interim result plots.

Generates plots from completed experiments:
1. R4/R5 integration comparison (dev + test seeds)
2. THUNDER nrun sweep (chr19)
3. Bugfix comparison
4. Optimized Ensemble (partial)

Usage:
  python -I src/round6_interim_plots.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = "plot/round6"


def plot_r4r5_integration():
    """Plot R4/R5 integration: dev vs test seeds."""
    dev_file = "results/round6/round4_round5_integration/r4r5_integration.csv"
    test_file = "results/round6/round4_round5_integration_test/r4r5_integration.csv"

    if not os.path.exists(dev_file) or not os.path.exists(test_file):
        return

    dev = pd.read_csv(dev_file)
    test = pd.read_csv(test_file)

    methods_order = [
        "R4_bestofN", "R4_trimmed", "R5_C3",
        "E1_avg", "E2_w03", "E2_w04", "E2_w05",
        "E3_pooled_trimmed", "E3_pooled_median", "E4_hier_avg",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, df, title in [(axes[0], dev, "Dev seeds (5000-9000)"),
                           (axes[1], test, "Test seeds (10000-19000)")]:
        summary = df.groupby("method").agg(
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std")
        ).reindex(methods_order).dropna()

        colors = ["gray" if m.startswith("R4") or m == "R5_C3"
                  else "steelblue" for m in summary.index]

        ax.barh(range(len(summary)), summary["MAE_mean"],
                xerr=summary["MAE_std"], capsize=3,
                color=colors, alpha=0.8)
        ax.set_yticks(range(len(summary)))
        ax.set_yticklabels(summary.index, fontsize=9)
        ax.set_xlabel("MAE")
        ax.set_title(title)
        ax.axvline(0.030, color="red", linestyle="--", alpha=0.5,
                    label="THUNDER nrun=5")
        ax.legend(fontsize=8)
        ax.invert_yaxis()

    plt.suptitle("R4/R5 Integration Methods", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "r4r5_integration.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: r4r5_integration.png")


def plot_nrun_sweep():
    """Plot THUNDER nrun sweep: chr19 vs full-genome + RIPHAMMER comparison."""
    thu_chr19 = "results/round6/thunder_nrun_sweep/thunder_nrun_sweep_chr19.csv"
    thu_full = "results/round6/thunder_nrun_sweep/thunder_nrun_sweep_fullgenome.csv"
    rip_file = "results/round6/riphammer_nrun_sweep/riphammer_nrun_sweep.csv"

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: THUNDER chr19 vs fullgenome
    ax = axes[0]
    if os.path.exists(thu_chr19):
        thu = pd.read_csv(thu_chr19)
        summary = thu.groupby("nrun").agg(
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std")
        ).reset_index()
        ax.errorbar(summary["nrun"], summary["MAE_mean"],
                     yerr=summary["MAE_std"], marker="s", capsize=4,
                     color="tab:blue", linewidth=2, label="chr19 (5 seeds)")

    if os.path.exists(thu_full):
        thuf = pd.read_csv(thu_full)
        for seed in sorted(thuf["seed"].unique()):
            sub = thuf[thuf["seed"] == seed].sort_values("nrun")
            ax.plot(sub["nrun"], sub["MAE"], "D--", alpha=0.6, markersize=5,
                    color="tab:red", label=f"fullgenome seed={seed}")

    ax.set_xlabel("nrun (random restarts)")
    ax.set_ylabel("MAE")
    ax.set_title("THUNDER R: chr19 vs Full-Genome")
    ax.set_xscale("log")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Panel 2: RIPHAMMER nrun sweep (full genome)
    ax = axes[1]
    if os.path.exists(rip_file):
        rip = pd.read_csv(rip_file)
        for ct, color in [("C3", "tab:blue"), ("C4", "tab:green")]:
            sub = rip[rip["method"].str.contains(ct)]
            for seed in sub["seed"].unique():
                ssub = sub[sub["seed"] == seed].sort_values("n_runs")
                ax.plot(ssub["n_runs"], ssub["MAE"], "o-", alpha=0.4,
                        markersize=4, color=color)

            summary = sub.groupby("n_runs").agg(
                MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std")
            ).reset_index()
            ax.errorbar(summary["n_runs"], summary["MAE_mean"],
                         yerr=summary["MAE_std"], marker="s", capsize=4,
                         color=color, linewidth=2, label=f"{ct} Mean ± SD",
                         zorder=10)

    ax.set_xlabel("n_runs (restarts)")
    ax.set_ylabel("MAE")
    ax.set_title("RIPHAMMER n_runs sweep (full genome)")
    ax.set_xscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 3: Head-to-head comparison (full genome, matched seeds)
    ax = axes[2]
    if os.path.exists(thu_full) and os.path.exists(rip_file):
        thuf = pd.read_csv(thu_full)
        rip = pd.read_csv(rip_file)

        thu_best = thuf.groupby("seed")["MAE"].min()
        rip_c3 = rip[rip["method"].str.contains("C3")]
        rip_best = rip_c3.groupby("seed")["MAE"].min()

        common = sorted(set(thu_best.index) & set(rip_best.index))
        if common:
            x = np.arange(len(common))
            w = 0.35
            ax.bar(x - w/2, [thu_best[s] for s in common], w,
                   color="tab:red", alpha=0.8, label="THUNDER best nrun")
            ax.bar(x + w/2, [rip_best[s] for s in common], w,
                   color="tab:blue", alpha=0.8, label="RIPHAMMER best C3")
            ax.set_xticks(x)
            ax.set_xticklabels([str(s) for s in common], fontsize=8)
            ax.set_xlabel("Seed")

        ax.set_ylabel("MAE (lower is better)")
        ax.set_title("Full-Genome: THUNDER vs RIPHAMMER")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "nrun_sweep_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: nrun_sweep_comparison.png")


def plot_bugfix():
    """Plot bugfix comparison."""
    bf_file = "results/round6/bugfix_comparison/bugfix_comparison.csv"
    if not os.path.exists(bf_file):
        return

    df = pd.read_csv(bf_file)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std")
    ).sort_values("MAE_mean")

    labels = {
        "baseline_bw5_s1cap200": "Baseline\n(FS bw=1 bug, s1=200)",
        "fix_fs_bw": "Fix FS bandwidth\n(FS bw=5, s1=200)",
        "fix_s1_cap": "Fix S1 cap\n(FS bw=1 bug, s1=500)",
        "fix_both": "Both fixes\n(FS bw=5, s1=500)",
    }

    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(summary))
    ax.bar(x, summary["MAE_mean"], yerr=summary["MAE_std"],
           capsize=4, color=["steelblue", "steelblue", "coral", "coral"],
           alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(m, m) for m in summary.index],
                        fontsize=8)
    ax.set_ylabel("MAE (mean ± SD, 5 dev seeds)")
    ax.set_title("Bugfix Impact on RIPHAMMER Accuracy")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "bugfix_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: bugfix_comparison.png")


def plot_filtered_consensus():
    """Plot filtered consensus results."""
    fc_file = "results/round6/filtered_consensus/filtered_consensus.csv"
    if not os.path.exists(fc_file):
        return

    df = pd.read_csv(fc_file)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        n=("MAE", "count"),
    ).sort_values("MAE_mean")

    categories = {
        "best_of_N": ("Best-of-N", "gray"),
        "full_C3": ("Full C3 (n=50)", "tab:blue"),
        "full_C4": ("Full C4 (n=50)", "tab:green"),
    }
    for frac in [20, 30, 50, 70]:
        categories[f"top{frac:02d}_C3"] = (f"Top {frac}% C3", "tab:orange")
        categories[f"top{frac:02d}_C4"] = (f"Top {frac}% C4", "lightsalmon")
    for n in [5, 10, 15, 20]:
        categories[f"first{n}_C3"] = (f"First {n} C3", "tab:red")

    methods_order = [
        "first20_C3", "first15_C3", "first10_C3", "first5_C3",
        "full_C3", "full_C4",
        "top20_C3", "top30_C3", "top50_C3", "top70_C3",
        "top20_C4", "top30_C4", "top50_C4", "top70_C4",
        "best_of_N",
    ]
    summary = summary.reindex(methods_order).dropna()

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [categories.get(m, ("", "gray"))[1] for m in summary.index]
    labels = [categories.get(m, (m, "gray"))[0] for m in summary.index]

    ax.barh(range(len(summary)), summary["MAE_mean"],
            xerr=summary["MAE_std"], capsize=3,
            color=colors, alpha=0.8)
    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("MAE")
    ax.set_title(f"Filtered Consensus Strategies ({int(summary['n'].iloc[0])} dev seeds)")
    ax.axvline(0.030, color="red", linestyle="--", alpha=0.5,
               label="THUNDER nrun=5 (fullgenome)")
    ax.legend(fontsize=8)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "filtered_consensus.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: filtered_consensus.png")


def plot_optimized_ensemble():
    """Plot optimized ensemble results."""
    oe_file = "results/round6/ensemble_optimized/ensemble_optimized.csv"
    if not os.path.exists(oe_file):
        return

    df = pd.read_csv(oe_file)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        n=("MAE", "count"),
    ).sort_values("MAE_mean")

    n_seeds = int(summary["n"].iloc[0])
    top12 = summary.head(12)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["steelblue" if "ens" in m or "pool" in m or "super" in m
              else "gray" for m in top12.index]
    ax.barh(range(len(top12)), top12["MAE_mean"],
            xerr=top12["MAE_std"], capsize=3,
            color=colors, alpha=0.8)
    ax.set_yticks(range(len(top12)))
    ax.set_yticklabels(top12.index, fontsize=9)
    ax.set_xlabel("MAE")
    ax.set_title(f"Optimized Ensemble ({n_seeds} test seeds)")
    ax.axvline(0.030, color="red", linestyle="--", alpha=0.5,
               label="THUNDER nrun=5")
    ax.legend(fontsize=8)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "optimized_ensemble.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: optimized_ensemble.png")


def plot_paired_test_seeds():
    """Plot paired comparison on test seeds: RIPHAMMER n20 + Ensemble vs THUNDER."""
    from scipy.stats import wilcoxon

    hh_file = "results/round5/head_to_head/head_to_head.csv"
    rip_file = "results/round6/riphammer_test_seeds/riphammer_test_seeds.csv"
    ens_file = "results/round6/ensemble_test_seeds/multi_ensemble.csv"

    if not all(os.path.exists(f) for f in [hh_file, rip_file, ens_file]):
        return

    hh = pd.read_csv(hh_file)
    rip = pd.read_csv(rip_file)
    ens = pd.read_csv(ens_file)
    ens_all = ens[ens["method"] == "Ensemble_all"][["seed", "MAE"]].rename(
        columns={"MAE": "Ens_all_MAE"})

    m = hh.merge(rip[["seed", "MAE"]].rename(columns={"MAE": "RIP_n20"}),
                 on="seed")
    m = m.merge(ens_all, on="seed")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: Seed-by-seed grouped bars
    ax = axes[0]
    seeds = m["seed"].values
    x = np.arange(len(seeds))
    w = 0.25
    ax.bar(x - w, m["RIP_n20"], w, color="tab:blue", alpha=0.8,
           label="RIPHAMMER n20 C3")
    ax.bar(x, m["Ens_all_MAE"], w, color="tab:green", alpha=0.8,
           label="Ensemble_all")
    ax.bar(x + w, m["THUNDER_nrun5_MAE"], w, color="tab:red", alpha=0.8,
           label="THUNDER nrun=5")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds], fontsize=8, rotation=45)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("Seed-by-Seed Comparison (Test Seeds)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # Panel 2: Summary bar chart
    ax = axes[1]
    methods = {
        "RIPHAMMER n20 C3": m["RIP_n20"],
        "Ensemble_all": m["Ens_all_MAE"],
        "THUNDER nrun=5": m["THUNDER_nrun5_MAE"],
        "THUNDER nrun=1": m["THUNDER_nrun1_MAE"],
    }
    names = list(methods.keys())
    means = [v.mean() for v in methods.values()]
    stds = [v.std() for v in methods.values()]
    colors = ["tab:blue", "tab:green", "tab:red", "salmon"]

    x2 = np.arange(len(names))
    ax.barh(x2, means, xerr=stds, capsize=4, color=colors, alpha=0.8)
    ax.set_yticks(x2)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("MAE (mean ± SD)")
    ax.invert_yaxis()

    for i, (name, vals) in enumerate(methods.items()):
        if name != "THUNDER nrun=5":
            wins = (vals.values < m["THUNDER_nrun5_MAE"].values).sum()
            _, p = wilcoxon(vals, m["THUNDER_nrun5_MAE"])
            ax.text(means[i] + stds[i] + 0.002, i,
                    "wins %d/10, p=%.2f" % (wins, p), fontsize=8, va="center")

    ax.set_title("Summary: Mean MAE ± SD (10 test seeds)")
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "paired_test_seeds.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: paired_test_seeds.png")


def plot_adaptive_ensemble():
    """Plot adaptive ensemble results: 4 configs + 5 strategies vs THUNDER."""
    from scipy.stats import wilcoxon

    ae_file = "results/round6/adaptive_ensemble/adaptive_ensemble.csv"
    thu_file = "results/round5/thunder_official/thunder_r_fullgenome.csv"

    if not os.path.exists(ae_file) or not os.path.exists(thu_file):
        return

    ae = pd.read_csv(ae_file)
    thu = pd.read_csv(thu_file)
    thu5 = thu[thu.method == "THUNDER_R_nrun5"].set_index("seed")

    strategies = ["adapt_loss_select", "adapt_loss_wavg", "adapt_agreement",
                  "adapt_stability", "adapt_simple_avg"]
    configs = ["R5_bw5", "R4_bw1", "bw10_FrobKL", "bw5_KLKL"]
    all_seeds = sorted(ae.seed.unique())
    common = sorted(set(all_seeds) & set(thu5.index))

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Panel 1: Seed-by-seed with all methods
    ax = axes[0]
    x = np.arange(len(common))
    w = 0.12
    thu_vals = [thu5.loc[s, "MAE"] for s in common]
    ax.bar(x - 2.5 * w, thu_vals, w, color="tab:red", alpha=0.8,
           label="THUNDER nrun=5")

    for i, (method, color) in enumerate([
        ("adapt_simple_avg", "tab:blue"),
        ("adapt_loss_wavg", "tab:cyan"),
        ("adapt_stability", "tab:orange"),
    ]):
        vals = [ae[(ae.seed == s) & (ae.method == method)].MAE.values[0]
                for s in common]
        ax.bar(x + (i - 1) * w, vals, w, color=color, alpha=0.8,
               label=method.replace("adapt_", ""))

    oracle_vals = [ae[(ae.seed == s) & ae.method.isin(configs)].MAE.min()
                   for s in common]
    ax.bar(x + 2 * w, oracle_vals, w, color="tab:green", alpha=0.8,
           label="Oracle (best config)")

    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in common], fontsize=7, rotation=45)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("Seed-by-Seed: Adaptive vs THUNDER")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")

    # Panel 2: Summary bars
    ax = axes[1]
    all_methods = ["adapt_simple_avg", "adapt_loss_wavg", "adapt_stability",
                   "adapt_agreement", "adapt_loss_select"] + configs + ["oracle"]
    means, stds, colors, labels = [], [], [], []
    for m in all_methods:
        if m == "oracle":
            vals = np.array(oracle_vals)
            c = "tab:green"
        else:
            vals = np.array([ae[(ae.seed == s) & (ae.method == m)].MAE.values[0]
                             for s in common])
            c = "tab:blue" if m.startswith("adapt_") else "gray"
        means.append(vals.mean())
        stds.append(vals.std())
        colors.append(c)
        labels.append(m.replace("adapt_", "A:"))

    y = np.arange(len(all_methods))
    ax.barh(y, means, xerr=stds, capsize=3, color=colors, alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(np.mean(thu_vals), color="red", linestyle="--", alpha=0.6,
               label=f"THUNDER nrun=5 ({np.mean(thu_vals):.3f})")
    ax.set_xlabel("MAE (mean ± SD)")
    ax.set_title(f"Adaptive Ensemble Summary ({len(common)} seeds)")
    ax.legend(fontsize=8)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis="x")

    # Panel 3: Wilcoxon p-values
    ax = axes[2]
    thu_arr = np.array(thu_vals)
    test_methods = strategies + ["oracle"]
    pvals, deltas, win_counts = [], [], []
    for m in test_methods:
        if m == "oracle":
            arr = np.array(oracle_vals)
        else:
            arr = np.array([ae[(ae.seed == s) & (ae.method == m)].MAE.values[0]
                            for s in common])
        _, p = wilcoxon(arr, thu_arr)
        pvals.append(p)
        deltas.append(thu_arr.mean() - arr.mean())
        win_counts.append(int(np.sum(arr < thu_arr)))

    y2 = np.arange(len(test_methods))
    bar_colors = ["green" if p < 0.05 else "orange" if p < 0.10 else "gray"
                  for p in pvals]
    ax.barh(y2, pvals, color=bar_colors, alpha=0.8)
    ax.axvline(0.05, color="red", linestyle="--", alpha=0.6, label="p=0.05")
    ax.set_yticks(y2)
    ax.set_yticklabels([m.replace("adapt_", "") for m in test_methods], fontsize=9)
    ax.set_xlabel("Wilcoxon p-value")
    ax.set_title("vs THUNDER nrun=5 (paired Wilcoxon)")
    ax.legend(fontsize=8)
    ax.invert_yaxis()

    for i, (p, d, w) in enumerate(zip(pvals, deltas, win_counts)):
        ax.text(max(p, 0.02) + 0.03, i,
                f"p={p:.3f}, Δ={d:+.4f}, {w}/{len(common)} wins",
                fontsize=8, va="center")

    ax.set_xlim(0, 1.2)
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "adaptive_ensemble.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: adaptive_ensemble.png")


def plot_thunder_nrun_fullgenome():
    """Plot THUNDER fullgenome nrun scaling: MAE vs compute time."""
    thu_file = "results/round6/thunder_nrun_sweep/thunder_nrun_sweep_fullgenome.csv"
    if not os.path.exists(thu_file):
        return

    df = pd.read_csv(thu_file)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: MAE vs nrun
    ax = axes[0]
    for seed in sorted(df.seed.unique()):
        sub = df[df.seed == seed].sort_values("nrun")
        ax.plot(sub["nrun"], sub["MAE"], "o-", markersize=6,
                label=f"seed {seed}")
    ax.set_xlabel("nrun (random restarts)")
    ax.set_ylabel("MAE")
    ax.set_title("THUNDER R: MAE vs nrun (Full Genome)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: MAE vs compute time
    ax = axes[1]
    for seed in sorted(df.seed.unique()):
        sub = df[df.seed == seed].sort_values("nrun")
        hours = sub["elapsed_seconds"] / 3600
        ax.plot(hours, sub["MAE"], "s-", markersize=8,
                label=f"seed {seed}")
        for _, row in sub.iterrows():
            ax.annotate(f"n={int(row['nrun'])}", (row["elapsed_seconds"]/3600, row["MAE"]),
                        fontsize=7, textcoords="offset points", xytext=(5, 5))

    ax.set_xlabel("Elapsed time (hours)")
    ax.set_ylabel("MAE")
    ax.set_title("THUNDER R: MAE vs Compute Time")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "thunder_nrun_fullgenome.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: thunder_nrun_fullgenome.png")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    plot_r4r5_integration()
    plot_nrun_sweep()
    plot_bugfix()
    plot_filtered_consensus()
    plot_optimized_ensemble()
    plot_paired_test_seeds()
    plot_adaptive_ensemble()
    plot_thunder_nrun_fullgenome()


if __name__ == "__main__":
    main()
