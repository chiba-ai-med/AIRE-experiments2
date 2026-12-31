#!/usr/bin/env python3
"""Round 4: Final figure generation for paper.

Reads all Round 4 CSVs and generates publication-quality plots.
Saves to plot/round4/ as both PDF and PNG.

Usage:
  python -I src/round4_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = "results/round4"
PLOT_DIR = "plot/round4"


def load_all():
    dfs = {}
    for name, path in [
        ("screening", "screening_v2/screening_chr19.csv"),
        ("thunder_r", "screening_v2/thunder_r_benchmark_chr19.csv"),
        ("exchange", "thunder_exchange/exchange_chr19.csv"),
        ("fullgenome", "fullgenome/fullgenome_validation.csv"),
        ("final_test", "final_test/final_test.csv"),
        ("ablation", "ablation/ablation.csv"),
        ("robustness", "robustness/robustness.csv"),
    ]:
        p = os.path.join(RESULTS_DIR, path)
        if os.path.exists(p):
            dfs[name] = pd.read_csv(p)
    return dfs


def save(fig, name):
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig.savefig(os.path.join(PLOT_DIR, f"{name}.pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(PLOT_DIR, f"{name}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  Saved {name}")


def fig_fullgenome_comparison(dfs):
    """Full-genome method comparison (main result figure)."""
    if "fullgenome" not in dfs:
        return
    df = dfs["fullgenome"]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")

    display_names = {
        "ConsFS+KL_5run_best_30pct": "Consensus\n(5-run, 30%)",
        "S4_bw5_ent+KL_15pct": "RIPHAMMER\nbw=5, 15%",
        "THUNDER_py_fixed": "THUNDER",
        "Ent+KL_30pct": "TwoStage\nEnt+KL, 30%",
        "R3_FS_ent+KL_30pct": "Round 3\nEnt+KL, 30%",
        "E1_thdS1_thdFS_ripS2": "Exchange\nE1",
        "Ent+KL_5pct": "TwoStage\nEnt+KL, 5%",
        "ConsFS+KL_5run_best_5pct": "Consensus\n(5-run, 5%)",
        "RIPHAMMER_baseline": "RIPHAMMER\nbaseline",
        "StdNMF": "StdNMF",
    }

    fig, ax = plt.subplots(figsize=(12, 5))
    methods = list(summary.index)
    x = np.arange(len(methods))
    colors = []
    for m in methods:
        if "THUNDER" in m:
            colors.append("#D32F2F")
        elif "RIPHAMMER" in m and "baseline" not in m:
            colors.append("#1976D2")
        elif "Cons" in m or "bw5" in m:
            colors.append("#1976D2")
        elif "Ent+KL" in m or "R3_FS" in m:
            colors.append("#64B5F6")
        elif "E1" in m:
            colors.append("#FFA726")
        else:
            colors.append("#9E9E9E")

    bars = ax.bar(x, summary["MAE_mean"], yerr=summary["MAE_std"],
                  color=colors, edgecolor="white", linewidth=0.5,
                  capsize=3, error_kw={"linewidth": 1})
    ax.set_xticks(x)
    ax.set_xticklabels([display_names.get(m, m) for m in methods],
                       fontsize=8, rotation=0)
    ax.set_ylabel("MAE (lower is better)", fontsize=11)
    ax.set_title("Full-genome validation (1.2M features, 5 repeats)", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 0.15)

    thd_mae = summary.loc["THUNDER_py_fixed", "MAE_mean"] if "THUNDER_py_fixed" in summary.index else None
    if thd_mae:
        ax.axhline(thd_mae, color="#D32F2F", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.text(len(methods)-0.5, thd_mae+0.002, "THUNDER", fontsize=8,
                color="#D32F2F", ha="right")

    fig.tight_layout()
    save(fig, "fig_fullgenome_comparison")


def fig_fraction_sweep(dfs):
    """Feature selection fraction sweep from chr19 screening."""
    if "screening" not in dfs:
        return
    df = dfs["screening"]
    frac_methods = [m for m in df["method"].unique() if m.startswith("S3_ent+KL_")]
    if not frac_methods:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    fracs = []
    maes = []
    stds = []
    for m in sorted(frac_methods, key=lambda x: int(x.split("_")[-1].replace("pct", ""))):
        pct = int(m.split("_")[-1].replace("pct", ""))
        sub = df[df["method"] == m]
        fracs.append(pct)
        maes.append(sub["MAE"].mean())
        stds.append(sub["MAE"].std())

    ax.errorbar(fracs, maes, yerr=stds, marker="o", linewidth=2, capsize=4,
                color="#1976D2", markersize=6)

    thd = df[df["method"] == "THUNDER_py_fixed"]
    if len(thd) > 0:
        ax.axhline(thd["MAE"].mean(), color="#D32F2F", linestyle="--", alpha=0.6)
        ax.fill_between([0, 105],
                        thd["MAE"].mean() - thd["MAE"].std(),
                        thd["MAE"].mean() + thd["MAE"].std(),
                        color="#D32F2F", alpha=0.1)
        ax.text(100, thd["MAE"].mean() + 0.003, "THUNDER", fontsize=9,
                color="#D32F2F", ha="right")

    ax.set_xlabel("Feature selection fraction (%)", fontsize=11)
    ax.set_ylabel("MAE (lower is better)", fontsize=11)
    ax.set_title("Effect of feature selection fraction (chr19, Ent+KL)", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, 105)
    fig.tight_layout()
    save(fig, "fig_fraction_sweep")


def fig_exchange(dfs):
    """THUNDER exchange experiments."""
    if "exchange" not in dfs:
        return
    df = dfs["exchange"]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")

    display_names = {
        "E8_consFS+KL_5run_best": "E8: Consensus+FS+KL",
        "BASE_THUNDER_py": "THUNDER (baseline)",
        "E6_ripFS_on_thdW_ripS2": "E6: RIP FS on THD W→RIP S2",
        "E2_ripS1_thdFS_thdS2": "E2: RIP S1→THD FS→THD S2",
        "E4_ripS1_ripFS_ripS2": "E4: RIP S1→RIP FS→RIP S2",
        "E5_thdFS_on_ripW_ripS2": "E5: THD FS on RIP W→RIP S2",
        "E1_thdS1_thdFS_ripS2": "E1: THD S1→THD FS→RIP S2",
        "E7_RIPHAMMER_best_config": "E7: RIPHAMMER best",
        "BASE_RIPHAMMER": "RIPHAMMER (baseline)",
        "E3_thdS1_ripFS_thdS2": "E3: THD S1→RIP FS→THD S2",
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    methods = list(summary.index)
    x = np.arange(len(methods))
    colors = ["#D32F2F" if "THUNDER" in m or "BASE_THUNDER" in m else
              "#9E9E9E" if "BASE_RIPHAMMER" in m else
              "#FFA726" for m in methods]

    ax.barh(x, summary["MAE_mean"], xerr=summary["MAE_std"],
            color=colors, edgecolor="white", capsize=3)
    ax.set_yticks(x)
    ax.set_yticklabels([display_names.get(m, m) for m in methods], fontsize=9)
    ax.set_xlabel("MAE (lower is better)", fontsize=11)
    ax.set_title("THUNDER ↔ RIPHAMMER exchange experiments (chr19)", fontsize=13)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_exchange")


def fig_efficiency(dfs):
    """Speed vs accuracy scatter."""
    if "fullgenome" not in dfs:
        return
    df = dfs["fullgenome"]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, row in summary.iterrows():
        if "THUNDER" in name:
            c, m = "#D32F2F", "s"
        elif name in ("ConsFS+KL_5run_best_30pct", "S4_bw5_ent+KL_15pct"):
            c, m = "#1976D2", "^"
        elif "RIPHAMMER" in name or "StdNMF" in name:
            c, m = "#9E9E9E", "o"
        else:
            c, m = "#64B5F6", "o"
        ax.scatter(row["time_mean"], row["MAE_mean"], c=c, marker=m, s=80, zorder=3)
        ax.errorbar(row["time_mean"], row["MAE_mean"], yerr=row["MAE_std"],
                     fmt="none", ecolor=c, alpha=0.5, capsize=2)
        label = name.replace("_", "\n", 1) if len(name) > 20 else name
        ax.annotate(label, (row["time_mean"], row["MAE_mean"]),
                    fontsize=7, xytext=(5, 5), textcoords="offset points")

    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("MAE (lower is better)", fontsize=11)
    ax.set_title("Accuracy vs Speed (full genome)", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_efficiency")


def fig_final_test(dfs):
    """Final test results with held-out seeds."""
    if "final_test" not in dfs:
        print("  final_test not available yet, skipping")
        return
    df = dfs["final_test"]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        n=("MAE", "count"),
    ).sort_values("MAE_mean")

    display_names = {
        "S4_bw5_ent+KL_15pct": "RIPHAMMER bw=5, 15%",
        "ConsFS+KL_5run": "Consensus (5-run)",
        "THUNDER_py": "THUNDER",
        "FS_ent+KL_15pct": "TwoStage 15%",
        "FS_ent+KL_5pct": "TwoStage 5%",
        "FS_ent+KL_30pct": "TwoStage 30%",
        "RIPHAMMER_orig": "RIPHAMMER baseline",
        "StdNMF_Frob": "StdNMF",
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    methods = list(summary.index)
    x = np.arange(len(methods))
    colors = []
    for m in methods:
        if "THUNDER" in m:
            colors.append("#D32F2F")
        elif m in ("S4_bw5_ent+KL_15pct", "ConsFS+KL_5run"):
            colors.append("#1976D2")
        elif "FS_ent" in m:
            colors.append("#64B5F6")
        else:
            colors.append("#9E9E9E")

    ax.bar(x, summary["MAE_mean"], yerr=summary["MAE_std"],
           color=colors, edgecolor="white", capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([display_names.get(m, m) for m in methods],
                       fontsize=9, rotation=30, ha="right")
    ax.set_ylabel("MAE (lower is better)", fontsize=11)
    ax.set_title("Final test (held-out seeds 10000-19000, 10 repeats)", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 0.15)

    thd_mae = summary.loc["THUNDER_py", "MAE_mean"] if "THUNDER_py" in summary.index else None
    if thd_mae:
        ax.axhline(thd_mae, color="#D32F2F", linestyle="--", alpha=0.5)

    fig.tight_layout()
    save(fig, "fig_final_test")


def fig_ablation(dfs):
    """Ablation study: contribution of each component."""
    if "ablation" not in dfs:
        print("  ablation not available, skipping")
        return
    df = dfs["ablation"]
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")

    display_names = {
        "Full_bw5_FS15_FrobKL": "Full model",
        "No_bandwidth(bw=1)": "No bandwidth\nmerging",
        "No_FS(100%)": "No feature\nselection",
        "Single_stage_KL": "Single-stage\nKL only",
        "S1=KL_S2=KL": "Both stages\nKL",
        "S1=Frob_S2=Frob": "Both stages\nFrobenius",
        "FS_5pct": "FS 5%",
        "FS_30pct": "FS 30%",
        "FS_50pct": "FS 50%",
        "bw=2": "bw=2",
        "bw=3": "bw=3",
        "bw=10": "bw=10",
    }

    fig, ax = plt.subplots(figsize=(12, 5))
    methods = list(summary.index)
    x = np.arange(len(methods))
    colors = []
    for m in methods:
        if m == "Full_bw5_FS15_FrobKL":
            colors.append("#1976D2")
        elif m.startswith("No_") or m == "Single_stage_KL":
            colors.append("#D32F2F")
        elif m.startswith("S1=") or m.startswith("FS_") or m.startswith("bw="):
            colors.append("#64B5F6")
        else:
            colors.append("#9E9E9E")

    ax.bar(x, summary["MAE_mean"], yerr=summary["MAE_std"],
           color=colors, edgecolor="white", capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([display_names.get(m, m) for m in methods],
                       fontsize=8, rotation=0)
    ax.set_ylabel("MAE (lower is better)", fontsize=11)
    ax.set_title("Ablation study (full genome, 1.2M features)", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    full_mae = summary.loc["Full_bw5_FS15_FrobKL", "MAE_mean"] if "Full_bw5_FS15_FrobKL" in summary.index else None
    if full_mae:
        ax.axhline(full_mae, color="#1976D2", linestyle="--", alpha=0.5, linewidth=0.8)

    fig.tight_layout()
    save(fig, "fig_ablation")


def fig_robustness(dfs):
    """Noise robustness: MAE degradation with noise level."""
    if "robustness" not in dfs:
        print("  robustness not available, skipping")
        return
    df = dfs["robustness"]
    df = df.dropna(subset=["MAE"])

    fig, ax = plt.subplots(figsize=(8, 5))
    method_colors = {
        "ConsFS+KL_5run": ("#1976D2", "^"),
        "FS_ent+KL_30pct": ("#64B5F6", "o"),
        "THUNDER_py": ("#D32F2F", "s"),
        "RIPHAMMER_orig": ("#9E9E9E", "D"),
        "StdNMF_Frob": ("#757575", "v"),
    }

    for method in df["method"].unique():
        sub = df[df["method"] == method]
        grouped = sub.groupby("noise_level").agg(
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        )
        c, m = method_colors.get(method, ("#000000", "o"))
        ax.errorbar(grouped.index * 100, grouped["MAE_mean"],
                     yerr=grouped["MAE_std"], marker=m, color=c,
                     linewidth=2, capsize=4, markersize=6, label=method)

    ax.set_xlabel("Noise level (% of signal std)", fontsize=11)
    ax.set_ylabel("MAE (lower is better)", fontsize=11)
    ax.set_title("Noise robustness (chr19)", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_robustness")


def main():
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    print("Loading results...")
    dfs = load_all()
    for name, df in dfs.items():
        print(f"  {name}: {len(df)} rows")

    print("\nGenerating figures...")
    fig_fullgenome_comparison(dfs)
    fig_fraction_sweep(dfs)
    fig_exchange(dfs)
    fig_efficiency(dfs)
    fig_final_test(dfs)
    fig_ablation(dfs)
    fig_robustness(dfs)
    print("\nDone!")


if __name__ == "__main__":
    main()
