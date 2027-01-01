#!/usr/bin/env python3
"""Round 5: Plot generation.

Generates figures for Round 5 results.

Usage:
  python -I src/round5_plots.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

PLOTDIR = "plot/round5"
RESULTDIR = "results/round5"
CELL_TYPES = ["CD4_SP_thymocyte", "DN_thymocyte", "DP_thymocyte", "Mature_Treg_GFP"]
CT_SHORT = {"CD4_SP_thymocyte": "CD4 SP", "DN_thymocyte": "DN",
            "DP_thymocyte": "DP", "Mature_Treg_GFP": "Treg"}


def fig_a_contact_reconstruction():
    """Contact map reconstruction quality by chromosome and cell type."""
    csv = os.path.join(RESULTDIR, "contact_reconstruction", "contact_reconstruction.csv")
    if not os.path.exists(csv):
        print("  Skipping fig_a: no contact reconstruction data", flush=True)
        return
    df = pd.read_csv(csv)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: Pearson r by chromosome, colored by cell type
    ax = axes[0]
    for ct in CELL_TYPES:
        sub = df[df["cell_type"] == ct].sort_values("chromosome")
        chroms = [c.replace("chr", "") for c in sub["chromosome"]]
        ax.plot(chroms, sub["pearson_r"], "o-", label=CT_SHORT[ct], markersize=3)
    ax.set_xlabel("Chromosome")
    ax.set_ylabel("Pearson r")
    ax.set_title("Contact reconstruction: Pearson r")
    ax.legend(fontsize=8)
    ax.set_ylim(0.998, 1.001)
    ax.tick_params(axis="x", rotation=45, labelsize=7)

    # Panel 2: SCC by chromosome
    ax = axes[1]
    for ct in CELL_TYPES:
        sub = df[df["cell_type"] == ct].sort_values("chromosome")
        chroms = [c.replace("chr", "") for c in sub["chromosome"]]
        ax.plot(chroms, sub["SCC"], "o-", label=CT_SHORT[ct], markersize=3)
    ax.set_xlabel("Chromosome")
    ax.set_ylabel("SCC")
    ax.set_title("Stratum-adjusted correlation")
    ax.legend(fontsize=8)
    ax.set_ylim(0.97, 1.001)
    ax.tick_params(axis="x", rotation=45, labelsize=7)

    # Panel 3: Relative Frobenius error by cell type (boxplot)
    ax = axes[2]
    data = [df[df["cell_type"] == ct]["relative_frobenius"].values for ct in CELL_TYPES]
    bp = ax.boxplot(data, tick_labels=[CT_SHORT[ct] for ct in CELL_TYPES])
    ax.set_ylabel("Relative Frobenius error")
    ax.set_title("Reconstruction error by cell type")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "fig_a_contact_reconstruction.png"), dpi=150)
    plt.close()
    print("  fig_a saved", flush=True)


def fig_b_paired_comparison():
    """Paired comparison of methods vs THUNDER R nrun=5."""
    csv = os.path.join(RESULTDIR, "statistics", "paired_comparison_round4.csv")
    if not os.path.exists(csv):
        print("  Skipping fig_b: no paired comparison data", flush=True)
        return
    df = pd.read_csv(csv)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: Paired MAE bar chart
    ax = axes[0]
    df_sorted = df.sort_values("mean_MAE")
    colors = ["#2ecc71" if w > l else "#e74c3c" if w < l else "#95a5a6"
              for w, l in zip(df_sorted["wins"], df_sorted["losses"])]
    bars = ax.barh(range(len(df_sorted)), df_sorted["mean_MAE"], color=colors)
    ax.axvline(df_sorted["thunder5_mean_MAE"].iloc[0], color="blue",
               linestyle="--", linewidth=1.5, label="THUNDER R nrun=5")
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted["method"], fontsize=8)
    ax.set_xlabel("Mean MAE")
    ax.set_title("Methods vs THUNDER R nrun=5\n(green=more wins, red=fewer)")
    ax.legend(fontsize=8)

    # Panel 2: Win/loss record
    ax = axes[1]
    methods = df_sorted["method"].values
    wins = df_sorted["wins"].values
    losses = df_sorted["losses"].values
    y = range(len(methods))
    ax.barh(y, wins, color="#2ecc71", label="Wins")
    ax.barh(y, -losses, color="#e74c3c", label="Losses")
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=8)
    ax.set_xlabel("Win/Loss count")
    ax.set_title("Win-loss vs THUNDER R nrun=5")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "fig_b_paired_comparison.png"), dpi=150)
    plt.close()
    print("  fig_b saved", flush=True)


def fig_c_true_H_analysis():
    """Section 2.1: True H characteristics per seed."""
    csv = os.path.join(RESULTDIR, "seed_diagnosis", "true_H_analysis.csv")
    if not os.path.exists(csv):
        print("  Skipping fig_c: no true H analysis data", flush=True)
        return
    df = pd.read_csv(csv)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    seeds = df["seed"].values
    x = range(len(seeds))

    ax = axes[0]
    ax.bar(x, df["condition_number"], color=["#e74c3c" if s == 6000 else "#3498db" for s in seeds])
    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Condition number")
    ax.set_title("True H condition number")

    ax = axes[1]
    ax.bar(x, df["max_ct_corr"], color=["#e74c3c" if s == 6000 else "#3498db" for s in seeds])
    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Max |correlation|")
    ax.set_title("Max cell-type correlation")

    ax = axes[2]
    ax.bar(x, df["effective_rank"], color=["#e74c3c" if s == 6000 else "#3498db" for s in seeds])
    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Effective rank")
    ax.set_title("True H effective rank")

    plt.suptitle("Seed 6000 diagnosis: True H characteristics", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "fig_c_true_H_analysis.png"), dpi=150)
    plt.close()
    print("  fig_c saved", flush=True)


def fig_d_init_analysis():
    """Section 2.3: Initialization analysis across seeds."""
    csv = os.path.join(RESULTDIR, "seed_diagnosis", "init_analysis_all.csv")
    if not os.path.exists(csv):
        print("  Skipping fig_d: no init analysis data", flush=True)
        return
    df = pd.read_csv(csv)

    seeds = sorted(df["seed"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: MAE distributions per seed
    ax = axes[0, 0]
    data = [df[df["seed"] == s]["MAE"].values for s in seeds]
    bp = ax.boxplot(data, labels=seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title("MAE distribution (50 inits)")
    ax.axhline(0.033, color="red", linestyle="--", alpha=0.5, label="THUNDER R")
    ax.legend(fontsize=7)

    # Row 1: MAE vs Stage2 loss scatter
    ax = axes[0, 1]
    for s in seeds:
        sub = df[df["seed"] == s]
        ax.scatter(sub["stage2_loss"], sub["MAE"], alpha=0.4, s=10, label=str(s))
    ax.set_xlabel("Stage2 loss (selected features)")
    ax.set_ylabel("MAE")
    ax.set_title("Stage2 loss vs MAE")
    ax.legend(fontsize=7)

    # Row 1: MAE vs Common Frobenius loss
    ax = axes[0, 2]
    for s in seeds:
        sub = df[df["seed"] == s]
        ax.scatter(sub["common_frob_loss"], sub["MAE"], alpha=0.4, s=10, label=str(s))
    ax.set_xlabel("Common Frobenius loss (all features)")
    ax.set_ylabel("MAE")
    ax.set_title("Common-loss vs MAE")
    ax.legend(fontsize=7)

    # Row 2: Oracle best vs loss-selected best
    ax = axes[1, 0]
    summary = []
    for s in seeds:
        sub = df[df["seed"] == s]
        oracle = sub["MAE"].min()
        s2_best = sub.loc[sub["stage2_loss"].idxmin(), "MAE"]
        cf_best = sub.loc[sub["common_frob_loss"].idxmin(), "MAE"]
        ck_best = sub.loc[sub["common_kl_loss"].idxmin(), "MAE"]
        summary.append({"seed": s, "oracle": oracle, "stage2_loss": s2_best,
                        "common_frob": cf_best, "common_kl": ck_best})
    sdf = pd.DataFrame(summary)
    x = range(len(seeds))
    w = 0.2
    ax.bar([i - 1.5*w for i in x], sdf["oracle"], w, label="Oracle best", color="#27ae60")
    ax.bar([i - 0.5*w for i in x], sdf["stage2_loss"], w, label="By stage2 loss", color="#2980b9")
    ax.bar([i + 0.5*w for i in x], sdf["common_frob"], w, label="By common Frob", color="#e67e22")
    ax.bar([i + 1.5*w for i in x], sdf["common_kl"], w, label="By common KL", color="#8e44ad")
    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title("Model selection comparison")
    ax.legend(fontsize=7)

    # Row 2: Stage1 MAE vs Stage2 MAE
    ax = axes[1, 1]
    for s in seeds:
        sub = df[df["seed"] == s]
        ax.scatter(sub["stage1_MAE"], sub["MAE"], alpha=0.4, s=10, label=str(s))
    ax.plot([0, 0.15], [0, 0.15], "k--", alpha=0.3)
    ax.set_xlabel("Stage1 MAE")
    ax.set_ylabel("Stage2 MAE (final)")
    ax.set_title("Stage1 → Stage2 improvement")
    ax.legend(fontsize=7)

    # Row 2: Spearman correlations
    ax = axes[1, 2]
    loss_cols = ["stage2_loss", "common_frob_loss", "common_kl_loss"]
    spearman_data = []
    for s in seeds:
        sub = df[df["seed"] == s]
        for lc in loss_cols:
            r, _ = stats.spearmanr(sub[lc], sub["MAE"])
            spearman_data.append({"seed": s, "loss": lc, "spearman_r": r})
    from scipy import stats
    sp_df = pd.DataFrame(spearman_data)
    for i, lc in enumerate(loss_cols):
        sub = sp_df[sp_df["loss"] == lc]
        ax.bar([j + i*0.25 for j in range(len(seeds))], sub["spearman_r"],
               0.25, label=lc.replace("_loss", "").replace("_", " "))
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Spearman r(loss, MAE)")
    ax.set_title("Loss-MAE correlation")
    ax.legend(fontsize=7)

    plt.suptitle("Seed diagnosis: Initialization analysis", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "fig_d_init_analysis.png"), dpi=150)
    plt.close()
    print("  fig_d saved", flush=True)


def fig_e_consensus_h():
    """Section 4: Consensus H method comparison."""
    csv = os.path.join(RESULTDIR, "consensus_h", "consensus_h_results.csv")
    if not os.path.exists(csv):
        print("  Skipping fig_e: no consensus H data", flush=True)
        return
    df = pd.read_csv(csv)

    methods = sorted(df["method"].unique())
    n_inits = sorted(df["n_init"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: MAE vs n_init for each method
    ax = axes[0]
    for method in methods:
        sub = df[df["method"] == method].groupby("n_init")["MAE"].mean()
        ax.plot(sub.index, sub.values, "o-", label=method, markersize=4)
    ax.set_xlabel("n_init")
    ax.set_ylabel("Mean MAE")
    ax.set_title("Consensus H methods vs n_init")
    ax.legend(fontsize=6, ncol=2)
    ax.set_xscale("log")

    # Panel 2: Best method at each n_init
    ax = axes[1]
    best_data = df.groupby(["method", "n_init"])["MAE"].mean().reset_index()
    for ni in n_inits:
        sub = best_data[best_data["n_init"] == ni].sort_values("MAE")
        top3 = sub.head(3)
        for rank, (_, row) in enumerate(top3.iterrows()):
            ax.scatter(ni, row["MAE"], s=50, zorder=5)
            if rank == 0:
                ax.annotate(row["method"], (ni, row["MAE"]),
                            fontsize=6, rotation=15, ha="left")
    ax.set_xlabel("n_init")
    ax.set_ylabel("Mean MAE")
    ax.set_title("Top 3 methods at each n_init")
    ax.set_xscale("log")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "fig_e_consensus_h.png"), dpi=150)
    plt.close()
    print("  fig_e saved", flush=True)


def fig_g_head_to_head():
    """RIPHAMMER vs THUNDER head-to-head across all seeds."""
    rip_r4_csv = os.path.join(RESULTDIR, "riphammer_round4_seeds",
                               "riphammer_round4_seeds.csv")
    rip_ft_csv = os.path.join(RESULTDIR, "final_test", "final_test.csv")
    thu_csv = os.path.join(RESULTDIR, "thunder_official",
                            "thunder_r_fullgenome.csv")
    for f in [rip_r4_csv, rip_ft_csv, thu_csv]:
        if not os.path.exists(f):
            print(f"  Skipping fig_g: missing {f}", flush=True)
            return

    rip = pd.concat([pd.read_csv(rip_r4_csv), pd.read_csv(rip_ft_csv)],
                     ignore_index=True)
    c3 = rip[rip.method == "RIPHAMMER_C3"].sort_values("seed")
    c4 = rip[rip.method == "RIPHAMMER_C4"].sort_values("seed")
    thu = pd.read_csv(thu_csv)
    t1 = thu[thu.method == "THUNDER_R_nrun1"].set_index("seed")
    t5 = thu[thu.method == "THUNDER_R_nrun5"].set_index("seed")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    seeds = c3["seed"].values
    x = range(len(seeds))

    ax = axes[0, 0]
    ax.plot(x, c3["MAE"].values, "o-", label="RIP C3", color="#e74c3c",
            markersize=3, linewidth=1)
    ax.plot(x, c4["MAE"].values, "s-", label="RIP C4", color="#9b59b6",
            markersize=3, linewidth=1)
    t1_maes = [t1.loc[s, "MAE"] if s in t1.index else np.nan for s in seeds]
    ax.plot(x, t1_maes, "D-", label="THU nrun=1", color="#3498db",
            markersize=5, linewidth=1.5)
    t5_maes = [t5.loc[s, "MAE"] if s in t5.index else np.nan for s in seeds]
    ax.plot(x, t5_maes, "^-", label="THU nrun=5", color="#2ecc71",
            markersize=5, linewidth=1.5)
    ax.axhline(0.030, color="gray", linestyle="--", alpha=0.5,
               label="Target (0.03)")
    ax.set_xticks(x[::3])
    ax.set_xticklabels([str(s) for s in seeds[::3]], rotation=45, fontsize=7)
    ax.set_ylabel("MAE")
    ax.set_title(f"Per-seed MAE ({len(seeds)} seeds)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylim(0, 0.08)

    ax = axes[0, 1]
    rip_time = c3["elapsed_seconds"].mean()
    t1_time = t1["elapsed_seconds"].mean()
    t5_time = t5["elapsed_seconds"].mean() if len(t5) > 0 else 0
    bars = ax.bar(["RIPHAMMER\n(n=10)", "THUNDER\nnrun=1", "THUNDER\nnrun=5"],
                  [rip_time, t1_time, t5_time],
                  color=["#e74c3c", "#3498db", "#2ecc71"])
    ax.set_ylabel("Mean time per seed (s)")
    ax.set_title("Computation time")
    for bar, val in zip(bars, [rip_time, t1_time, t5_time]):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                f"{val:.0f}s", ha="center", va="bottom", fontsize=10)

    ax = axes[1, 0]
    data = [c3["MAE"].values, c4["MAE"].values]
    labels = [f"RIP C3\n(n={len(c3)})", f"RIP C4\n(n={len(c4)})"]
    if len(t1) >= 3:
        data.append(t1["MAE"].values)
        labels.append(f"THU n1\n(n={len(t1)})")
    if len(t5) >= 3:
        data.append(t5["MAE"].values)
        labels.append(f"THU n5\n(n={len(t5)})")
    ax.boxplot(data, tick_labels=labels)
    ax.axhline(0.030, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylabel("MAE")
    ax.set_title("MAE distribution")

    ax = axes[1, 1]
    for name, maes, color in [("RIP C3", c3["MAE"].values, "#e74c3c"),
                                ("RIP C4", c4["MAE"].values, "#9b59b6"),
                                ("THU nrun=1", t1["MAE"].values, "#3498db")]:
        sorted_m = np.sort(maes)
        ecdf = np.arange(1, len(sorted_m) + 1) / len(sorted_m)
        ax.step(sorted_m, ecdf, label=name, color=color, linewidth=2)
    if len(t5) >= 3:
        sorted_m = np.sort(t5["MAE"].values)
        ecdf = np.arange(1, len(sorted_m) + 1) / len(sorted_m)
        ax.step(sorted_m, ecdf, label="THU nrun=5", color="#2ecc71",
                linewidth=2)
    ax.axvline(0.030, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("MAE")
    ax.set_ylabel("Cumulative proportion")
    ax.set_title("Empirical CDF")
    ax.legend(fontsize=8)

    plt.suptitle("RIPHAMMER vs THUNDER", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "fig_g_head_to_head.png"), dpi=150)
    plt.close()
    print("  fig_g saved", flush=True)


def fig_h_noise_robustness():
    """Noise robustness degradation curves."""
    csv = os.path.join(RESULTDIR, "noise_robustness", "noise_robustness.csv")
    if not os.path.exists(csv):
        print("  Skipping fig_h: no noise data", flush=True)
        return

    df = pd.read_csv(csv)
    colors = ["#e74c3c", "#3498db", "#2ecc71"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    for i, seed in enumerate(sorted(df.seed.unique())):
        sub = df[(df.seed == seed) & (df.noise_type == "gaussian")].sort_values(
            "noise_level", ascending=False)
        ax.plot(sub["noise_level"], sub["MAE"], "o-", label=f"Seed {seed}",
                color=colors[i], alpha=0.8)
        base = df[(df.seed == seed) & (df.noise_type == "none")]["MAE"].values[0]
        ax.axhline(base, color=colors[i], linestyle=":", alpha=0.3)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("MAE")
    ax.set_title("Gaussian noise")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 0.25)
    ax.invert_xaxis()

    ax = axes[1]
    for i, seed in enumerate(sorted(df.seed.unique())):
        sub = df[(df.seed == seed) &
                 (df.noise_type == "zero_inflation")].sort_values("noise_level")
        ax.plot(sub["noise_level"], sub["MAE"], "o-", label=f"Seed {seed}",
                color=colors[i], alpha=0.8)
        base = df[(df.seed == seed) & (df.noise_type == "none")]["MAE"].values[0]
        ax.axhline(base, color=colors[i], linestyle=":", alpha=0.3)
    ax.set_xlabel("Zero fraction")
    ax.set_ylabel("MAE")
    ax.set_title("Zero inflation (sparsity)")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 0.25)

    ax = axes[2]
    conditions = ["Clean", "G30", "G20", "G10", "ZI10%", "ZI30%", "ZI50%",
                  "Poisson"]
    means, stds = [], []
    for nt, nl in [("none", 0), ("gaussian", 30), ("gaussian", 20),
                    ("gaussian", 10), ("zero_inflation", 0.1),
                    ("zero_inflation", 0.3), ("zero_inflation", 0.5)]:
        sub = df[(df.noise_type == nt) & (df.noise_level == nl)]
        means.append(sub["MAE"].mean())
        stds.append(sub["MAE"].std())
    psub = df[df.noise_type == "poisson"]
    means.append(psub["MAE"].mean())
    stds.append(psub["MAE"].std())
    barcolors = ["#2ecc71"] + ["#3498db"] * 3 + ["#e67e22"] * 3 + ["#e74c3c"]
    ax.bar(range(len(conditions)), means, yerr=stds, color=barcolors,
           alpha=0.8, capsize=3)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, fontsize=8)
    ax.set_ylabel("MAE")
    ax.set_title("Degradation summary")
    ax.axhline(0.03, color="gray", linestyle="--", alpha=0.5,
               label="Target (0.03)")
    ax.legend(fontsize=8)

    plt.suptitle("RIPHAMMER C3: Noise Robustness", fontsize=14,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "fig_h_noise_robustness.png"), dpi=150)
    plt.close()
    print("  fig_h saved", flush=True)


def fig_i_multi_ensemble():
    """Multi-model ensemble results."""
    csv = os.path.join(RESULTDIR, "multi_ensemble", "multi_ensemble.csv")
    if not os.path.exists(csv):
        print("  Skipping fig_i: no ensemble data", flush=True)
        return

    df = pd.read_csv(csv)
    methods = ["A_bw5_FrobKL", "B_bw10_FrobKL", "C_KL_bw5_single",
               "D_bw5_KLKL", "Ensemble_all", "Ensemble_AB"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    for m in methods:
        sub = df[df.method == m].sort_values("seed")
        ax.plot(sub["seed"], sub["MAE"], "o-", label=m, markersize=5)
    ax.axhline(0.030, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Seed")
    ax.set_ylabel("MAE")
    ax.set_title("Per-seed MAE by configuration")
    ax.legend(fontsize=7)

    ax = axes[1]
    means = [df[df.method == m]["MAE"].mean() for m in methods]
    colors = ["#e74c3c", "#3498db", "#e67e22", "#9b59b6", "#2ecc71",
              "#1abc9c"]
    ax.bar(range(len(methods)), means, color=colors, alpha=0.8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=7)
    ax.set_ylabel("Mean MAE")
    ax.set_title("Mean MAE across seeds")
    ax.axhline(0.030, color="gray", linestyle="--", alpha=0.5)

    plt.suptitle("Multi-model Ensemble", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTDIR, "fig_i_multi_ensemble.png"), dpi=150)
    plt.close()
    print("  fig_i saved", flush=True)


def main():
    os.makedirs(PLOTDIR, exist_ok=True)
    from scipy import stats as _stats
    global stats
    stats = _stats

    print("Generating Round 5 plots...", flush=True)
    fig_a_contact_reconstruction()
    fig_b_paired_comparison()
    fig_c_true_H_analysis()
    fig_d_init_analysis()
    fig_e_consensus_h()
    fig_g_head_to_head()
    fig_h_noise_robustness()
    fig_i_multi_ensemble()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
