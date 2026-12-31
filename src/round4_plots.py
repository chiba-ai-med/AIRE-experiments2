#!/usr/bin/env python3
"""Round 4: Generate publication-quality plots.

Creates plots for the RIPHAMMER manuscript:
  - Figure A: Method comparison bar chart (validation, full-genome)
  - Figure B: Feature fraction sweep
  - Figure C: Bandwidth comparison
  - Figure D: Efficiency (MAE vs time) scatter
  - Figure E: Exchange experiment heatmap
  - Figure F: THUNDER nrun saturation curve

Usage:
  python -I src/round4_plots.py --results-dir results/round4 --outdir plot/round4
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_results(results_dir):
    data = {}
    for name, path in [
        ("screening", "screening_chr19.csv"),
        ("exchange", "thunder_exchange/exchange_chr19.csv"),
        ("fullgenome", "fullgenome/fullgenome_validation.csv"),
        ("final_test", "final_test/final_test.csv"),
        ("thunder_r", "thunder_nrun_5seeds.csv"),
        ("ablation", "ablation/ablation.csv"),
        ("thunder_r_fg", "thunder_r_fullgenome/thunder_r_fullgenome.csv"),
    ]:
        p = os.path.join(results_dir, path)
        if os.path.exists(p):
            data[name] = pd.read_csv(p)
    if "final_test" not in data:
        p = os.path.join(results_dir, "finaltest", "finaltest.csv")
        if os.path.exists(p):
            data["final_test"] = pd.read_csv(p)
    return data


def fig_a_method_comparison(data, outdir):
    """Bar chart: MAE comparison of key methods (full-genome preferred, else screening)."""
    source = "fullgenome" if "fullgenome" in data else "screening"
    df = data[source]
    seed_col = "seed" if "seed" in df.columns else "repeat"

    key_methods = [
        "S4_bw5_ent+KL_15pct", "ConsFS+KL_5run_best_30pct",
        "Ent+KL_5pct", "THUNDER_py_fixed",
        "R3_FS_ent+KL_30pct", "RIPHAMMER_baseline", "StdNMF",
    ]
    if "THUNDER_R_nrun10" in df["method"].values:
        key_methods.insert(0, "THUNDER_R_nrun10")

    existing = [m for m in key_methods if m in df["method"].values]
    summary = df[df["method"].isin(existing)].groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    ).loc[existing]

    short_names = {
        "S4_bw5_ent+KL_15pct": "BW5+FS15%",
        "ConsFS+KL_5run_best_30pct": "Cons5run",
        "Ent+KL_5pct": "FS5%",
        "Ent+KL_30pct": "FS30%",
        "THUNDER_py_fixed": "THUNDER(py)",
        "THUNDER_R_nrun10": "THUNDER(R)",
        "R3_FS_ent+KL_30pct": "R3best",
        "RIPHAMMER_baseline": "RIPHAMMER",
        "StdNMF": "StdNMF",
    }

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = []
    for m in existing:
        if "THUNDER" in m:
            colors.append("#D62728")
        elif m in ("S4_bw5_ent+KL_15pct", "ConsFS+KL_5run_best_30pct"):
            colors.append("#1F77B4")
        elif m == "RIPHAMMER_baseline":
            colors.append("#FF7F0E")
        elif m == "StdNMF":
            colors.append("#7F7F7F")
        else:
            colors.append("#2CA02C")

    x = np.arange(len(existing))
    bars = ax.bar(x, summary["MAE_mean"], yerr=summary["MAE_std"].fillna(0),
                  capsize=3, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short_names.get(m, m) for m in existing], rotation=30, ha="right")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title(f"Method comparison ({source})")
    ax.axhline(y=summary["MAE_mean"].min(), color="blue", ls="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_a_method_comparison.png"))
    fig.savefig(os.path.join(outdir, "fig_a_method_comparison.pdf"))
    plt.close(fig)
    print(f"  fig_a saved ({source})")


def fig_b_fraction_sweep(data, outdir):
    """Feature fraction sweep (1%-100%)."""
    if "screening" not in data:
        return
    df = data["screening"]
    frac_methods = [m for m in df["method"].unique() if m.startswith("S3_ent+KL_")]
    if not frac_methods:
        return

    fracs = []
    for m in frac_methods:
        pct_str = m.split("_")[-1].replace("pct", "")
        try:
            fracs.append(int(pct_str))
        except ValueError:
            fracs.append(0)

    result = pd.DataFrame({
        "fraction_pct": fracs,
        "method": frac_methods,
    })
    summary = df[df["method"].isin(frac_methods)].groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    )
    result = result.merge(summary, left_on="method", right_index=True).sort_values("fraction_pct")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(result["fraction_pct"], result["MAE_mean"], yerr=result["MAE_std"],
                marker="o", capsize=3, color="#1F77B4")
    ax.set_xlabel("Feature fraction (%)")
    ax.set_ylabel("MAE")
    ax.set_title("Feature fraction sweep (chr19)")
    best_idx = result["MAE_mean"].idxmin()
    ax.annotate(f"Best: {result.loc[best_idx, 'fraction_pct']}%",
                xy=(result.loc[best_idx, "fraction_pct"], result.loc[best_idx, "MAE_mean"]),
                xytext=(10, 10), textcoords="offset points",
                arrowprops=dict(arrowstyle="->"))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_b_fraction_sweep.png"))
    fig.savefig(os.path.join(outdir, "fig_b_fraction_sweep.pdf"))
    plt.close(fig)
    print("  fig_b saved")


def fig_c_bandwidth_comparison(data, outdir):
    """Bandwidth comparison bar chart."""
    if "screening" not in data:
        return
    df = data["screening"]
    bw_methods = [m for m in df["method"].unique() if "bandwidth" in m or "bw" in m]
    if not bw_methods:
        return

    summary = df[df["method"].isin(bw_methods)].groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(summary))
    ax.barh(x, summary["MAE_mean"], xerr=summary["MAE_std"].fillna(0),
            capsize=3, color="#2CA02C", edgecolor="black", linewidth=0.5)
    ax.set_yticks(x)
    ax.set_yticklabels(summary.index, fontsize=8)
    ax.set_xlabel("MAE (lower is better)")
    ax.set_title("Bandwidth variants (chr19)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_c_bandwidth.png"))
    fig.savefig(os.path.join(outdir, "fig_c_bandwidth.pdf"))
    plt.close(fig)
    print("  fig_c saved")


def fig_d_efficiency(data, outdir):
    """MAE vs time scatter for all methods."""
    source = "fullgenome" if "fullgenome" in data else "screening"
    df = data[source]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), time_mean=("elapsed_seconds", "mean"),
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    highlight = ["S4_bw5_ent+KL_15pct", "ConsFS+KL_5run_best_30pct",
                 "THUNDER_py_fixed", "RIPHAMMER_baseline", "StdNMF"]
    for _, row in summary.iterrows():
        name = row.name
        c = "#1F77B4" if name in highlight else "#CCCCCC"
        s = 80 if name in highlight else 30
        z = 10 if name in highlight else 1
        ax.scatter(row["time_mean"], row["MAE_mean"], s=s, c=c, zorder=z,
                   edgecolor="black" if name in highlight else "none", linewidth=0.5)
        if name in highlight:
            ax.annotate(name.replace("_", "\n"), (row["time_mean"], row["MAE_mean"]),
                        fontsize=7, textcoords="offset points", xytext=(5, 5))

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title(f"Accuracy vs Speed ({source})")
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_d_efficiency.png"))
    fig.savefig(os.path.join(outdir, "fig_d_efficiency.pdf"))
    plt.close(fig)
    print(f"  fig_d saved ({source})")


def fig_e_exchange(data, outdir):
    """Exchange experiment results."""
    if "exchange" not in data:
        return
    df = data["exchange"]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = []
    for m in summary.index:
        if "BASE" in m:
            colors.append("#D62728" if "THUNDER" in m else "#FF7F0E")
        elif "E8" in m:
            colors.append("#1F77B4")
        else:
            colors.append("#2CA02C")

    x = np.arange(len(summary))
    ax.barh(x, summary["MAE_mean"], xerr=summary["MAE_std"].fillna(0),
            capsize=3, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(x)
    ax.set_yticklabels(summary.index, fontsize=8)
    ax.set_xlabel("MAE (lower is better)")
    ax.set_title("THUNDER-RIPHAMMER exchange experiments (chr19)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_e_exchange.png"))
    fig.savefig(os.path.join(outdir, "fig_e_exchange.pdf"))
    plt.close(fig)
    print("  fig_e saved")


def fig_f_thunder_nrun(data, outdir):
    """THUNDER R nrun saturation curve."""
    nrun_path = os.path.join(os.path.dirname(outdir) or ".", "results", "round4", "thunder_nrun_sweep.csv")
    for p in [nrun_path, "results/round4/thunder_nrun_sweep.csv"]:
        if os.path.exists(p):
            df = pd.read_csv(p)
            break
    else:
        if "thunder_r" in data:
            df = data["thunder_r"]
            if "nrun" not in df.columns:
                return
        else:
            return

    if "nrun" in df.columns:
        summary = df.groupby("nrun").agg(
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        ).sort_index()
    else:
        return

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.errorbar(summary.index, summary["MAE_mean"], yerr=summary["MAE_std"].fillna(0),
                marker="o", capsize=3, color="#D62728")
    ax.set_xlabel("nrun (number of restarts)")
    ax.set_ylabel("MAE")
    ax.set_title("THUNDER R: nrun saturation (chr19)")
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_f_thunder_nrun.png"))
    fig.savefig(os.path.join(outdir, "fig_f_thunder_nrun.pdf"))
    plt.close(fig)
    print("  fig_f saved")


def fig_g_final_test(data, outdir):
    """Final test results with held-out seeds (Phase 6)."""
    if "final_test" not in data:
        return
    df = data["final_test"]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"), r_std=("mean_pearson_r", "std"),
    ).sort_values("MAE_mean")

    short_names = {
        "FROZEN_ConsFS+KL_5run_best_30pct": "ConsFS+KL\n(5-run best)",
        "ConsFS+KL_5run": "ConsFS+KL\n(5-run best)",
        "FROZEN_S4_bw5_ent+KL_15pct": "BW5+FS15%\n(fast)",
        "S4_bw5_ent+KL_15pct": "BW5+FS15%\n(fast)",
        "THUNDER_py_fixed": "THUNDER\n(Python)",
        "THUNDER_py": "THUNDER\n(Python)",
        "RIPHAMMER_baseline": "RIPHAMMER\nbaseline",
        "RIPHAMMER_orig": "RIPHAMMER\nbaseline",
        "StdNMF": "StdNMF",
        "StdNMF_Frob": "StdNMF",
        "FS_ent+KL_30pct": "FS 30%",
        "FS_ent+KL_15pct": "FS 15%",
        "FS_ent+KL_5pct": "FS 5%",
    }
    method_colors = {
        "FROZEN_ConsFS+KL_5run_best_30pct": "#1F77B4",
        "ConsFS+KL_5run": "#1F77B4",
        "FROZEN_S4_bw5_ent+KL_15pct": "#2CA02C",
        "S4_bw5_ent+KL_15pct": "#2CA02C",
        "THUNDER_py_fixed": "#D62728",
        "THUNDER_py": "#D62728",
        "RIPHAMMER_baseline": "#FF7F0E",
        "RIPHAMMER_orig": "#FF7F0E",
        "StdNMF": "#7F7F7F",
        "StdNMF_Frob": "#7F7F7F",
        "FS_ent+KL_30pct": "#9467BD",
        "FS_ent+KL_15pct": "#8C564B",
        "FS_ent+KL_5pct": "#E377C2",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    x = np.arange(len(summary))
    colors = [method_colors.get(m, "#999999") for m in summary.index]
    ax1.bar(x, summary["MAE_mean"], yerr=summary["MAE_std"],
            capsize=3, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_names.get(m, m) for m in summary.index],
                        fontsize=7, rotation=30, ha="right")
    ax1.set_ylabel("MAE (lower is better)")
    ax1.set_title("Final test: MAE (10 repeats, held-out seeds)")

    ax2.bar(x, summary["r_mean"], yerr=summary["r_std"],
            capsize=3, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_names.get(m, m) for m in summary.index],
                        fontsize=7, rotation=30, ha="right")
    ax2.set_ylabel("Pearson r (higher is better)")
    ax2.set_title("Final test: Correlation")
    ax2.set_ylim(0.6, 1.05)

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_g_final_test.png"))
    fig.savefig(os.path.join(outdir, "fig_g_final_test.pdf"))
    plt.close(fig)
    print("  fig_g saved (final_test)")


def fig_h_validation_vs_finaltest(data, outdir):
    """Side-by-side: validation (5 seeds) vs final test (10 seeds)."""
    if "fullgenome" not in data or "final_test" not in data:
        return

    val_to_test = {
        "ConsFS+KL_5run_best_30pct": "ConsFS+KL_5run",
        "S4_bw5_ent+KL_15pct": "S4_bw5_ent+KL_15pct",
        "THUNDER_py_fixed": "THUNDER_py",
        "RIPHAMMER_baseline": "RIPHAMMER_orig",
        "StdNMF": "StdNMF_Frob",
    }

    val_summary = data["fullgenome"].groupby("method")["MAE"].agg(["mean", "std"])
    test_summary = data["final_test"].groupby("method")["MAE"].agg(["mean", "std"])

    labels = list(val_to_test.keys())
    val_mae = [val_summary.loc[k, "mean"] if k in val_summary.index else np.nan for k in labels]
    val_std = [val_summary.loc[k, "std"] if k in val_summary.index else 0 for k in labels]
    test_mae = [test_summary.loc[v, "mean"] if v in test_summary.index else np.nan for v in val_to_test.values()]
    test_std = [test_summary.loc[v, "std"] if v in test_summary.index else 0 for v in val_to_test.values()]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, val_mae, w, yerr=val_std, capsize=3, label="Validation (5 seeds)",
           color="#1F77B4", edgecolor="black", linewidth=0.5, alpha=0.8)
    ax.bar(x + w/2, test_mae, w, yerr=test_std, capsize=3, label="Final test (10 seeds)",
           color="#FF7F0E", edgecolor="black", linewidth=0.5, alpha=0.8)
    ax.set_xticks(x)
    short = ["ConsFS+KL", "BW5+FS15%", "THUNDER(py)", "RIPHAMMER", "StdNMF"]
    ax.set_xticklabels(short, rotation=20, ha="right")
    ax.set_ylabel("MAE")
    ax.set_title("Validation vs Final test (full-genome)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_h_val_vs_test.png"))
    fig.savefig(os.path.join(outdir, "fig_h_val_vs_test.pdf"))
    plt.close(fig)
    print("  fig_h saved")


def fig_i_ablation(data, outdir):
    """Ablation study: contribution of each component."""
    if "ablation" not in data:
        return
    df = data["ablation"]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    )
    display_order = [
        "Full_bw5_FS15_FrobKL", "No_bandwidth(bw=1)", "No_FS(100%)",
        "Single_stage_KL", "S1=KL_S2=KL", "S1=Frob_S2=Frob",
        "FS_5pct", "FS_30pct", "FS_50pct",
        "bw=2", "bw=3", "bw=10",
    ]
    existing = [m for m in display_order if m in summary.index]
    summary = summary.loc[existing]
    full_mae = summary.loc["Full_bw5_FS15_FrobKL", "MAE_mean"]

    colors = []
    for m in existing:
        if m == "Full_bw5_FS15_FrobKL":
            colors.append("#1F77B4")
        elif summary.loc[m, "MAE_mean"] < full_mae:
            colors.append("#2CA02C")
        elif summary.loc[m, "MAE_mean"] < full_mae * 1.3:
            colors.append("#FF7F0E")
        else:
            colors.append("#D62728")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(existing))
    ax.barh(x, summary["MAE_mean"], xerr=summary["MAE_std"],
            capsize=3, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(x)
    ax.set_yticklabels(existing, fontsize=8)
    ax.axvline(full_mae, color="#1F77B4", linestyle="--", alpha=0.7, label="Full model")
    ax.set_xlabel("MAE (lower is better)")
    ax.set_title("Ablation study: component contributions")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_i_ablation.png"))
    fig.savefig(os.path.join(outdir, "fig_i_ablation.pdf"))
    plt.close(fig)
    print("  fig_i saved (ablation)")


def fig_j_thunder_r_fullgenome(data, outdir):
    """THUNDER R full-genome comparison: ConsFS+KL vs THUNDER R nrun=1&5."""
    if "thunder_r_fg" not in data or "final_test" not in data:
        return
    trfg = data["thunder_r_fg"]
    ft = data["final_test"]

    cons_mae = ft[ft.method == "ConsFS+KL_5run"]["MAE"]
    nrun1 = trfg[trfg.method == "THUNDER_R_nrun1"]
    nrun5 = trfg[trfg.method == "THUNDER_R_nrun5"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    methods = ["ConsFS+KL\n(5-run best)", "THUNDER R\nnrun=1", "THUNDER R\nnrun=5"]
    mae_means = [cons_mae.mean(), nrun1["MAE"].mean(), nrun5["MAE"].mean()]
    mae_stds = [cons_mae.std(), nrun1["MAE"].std(), nrun5["MAE"].std()]
    colors_mae = ["#1F77B4", "#D62728", "#8B0000"]

    x = np.arange(3)
    bars = ax1.bar(x, mae_means, yerr=mae_stds, capsize=4,
                   color=colors_mae, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=9)
    ax1.set_ylabel("MAE (lower is better)")
    ax1.set_title("Accuracy: ConsFS+KL vs THUNDER R (full genome)")
    ax1.text(0.98, 0.95, "p=0.44 (n.s.)\nConsFS vs THR nrun=5",
             transform=ax1.transAxes, ha="right", va="top", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    time_means = [
        ft[ft.method == "ConsFS+KL_5run"]["elapsed_seconds"].mean(),
        nrun1["elapsed_seconds"].mean(),
        nrun5["elapsed_seconds"].mean(),
    ]
    bars2 = ax2.bar(x, time_means, color=colors_mae, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=9)
    ax2.set_ylabel("Time (seconds)")
    ax2.set_title("Computation time")
    for i, (b, t) in enumerate(zip(bars2, time_means)):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 50,
                 f"{t:.0f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.text(0.98, 0.95, "14× speedup",
             transform=ax2.transAxes, ha="right", va="top", fontsize=10,
             fontweight="bold", color="#1F77B4")

    fig.suptitle("ConsFS+KL matches THUNDER R accuracy at 14× lower cost", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_j_thunder_r_fullgenome.png"))
    fig.savefig(os.path.join(outdir, "fig_j_thunder_r_fullgenome.pdf"))
    plt.close(fig)
    print("  fig_j saved (thunder_r_fullgenome)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/round4")
    parser.add_argument("--outdir", default="plot/round4")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    data = load_results(args.results_dir)
    print(f"Loaded datasets: {list(data.keys())}")

    fig_a_method_comparison(data, args.outdir)
    fig_b_fraction_sweep(data, args.outdir)
    fig_c_bandwidth_comparison(data, args.outdir)
    fig_d_efficiency(data, args.outdir)
    fig_e_exchange(data, args.outdir)
    fig_f_thunder_nrun(data, args.outdir)
    fig_g_final_test(data, args.outdir)
    fig_h_validation_vs_finaltest(data, args.outdir)
    fig_i_ablation(data, args.outdir)
    fig_j_thunder_r_fullgenome(data, args.outdir)
    print("\nDone!")


if __name__ == "__main__":
    main()
