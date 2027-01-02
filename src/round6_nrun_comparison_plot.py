#!/usr/bin/env python3
"""Round 6: nrun sweep comparison plot for THUNDER and RIPHAMMER.

Reads results from:
  - results/round6/thunder_nrun_sweep/thunder_nrun_sweep_chr19.csv
  - results/round6/riphammer_nrun_sweep/riphammer_nrun_sweep.csv

Output:
  - plot/round6/nrun_sweep_comparison.png

Usage:
  python -I src/round6_nrun_comparison_plot.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = "plot/round6"

def main():
    os.makedirs(OUTDIR, exist_ok=True)

    # THUNDER nrun sweep
    thu_file = "results/round6/thunder_nrun_sweep/thunder_nrun_sweep_chr19.csv"
    rip_file = "results/round6/riphammer_nrun_sweep/riphammer_nrun_sweep.csv"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: THUNDER nrun sweep (chr19)
    if os.path.exists(thu_file):
        thu = pd.read_csv(thu_file)
        thu_summary = thu.groupby("nrun").agg(
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
            n=("MAE", "count"),
            time_mean=("elapsed_seconds", "mean"),
        ).reset_index()

        ax = axes[0]
        ax.errorbar(thu_summary["nrun"], thu_summary["MAE_mean"],
                     yerr=thu_summary["MAE_std"], marker="o", capsize=3,
                     color="tab:red", label="THUNDER R (chr19)")
        ax.set_xlabel("nrun (random restarts)")
        ax.set_ylabel("MAE")
        ax.set_title("THUNDER R: MAE vs nrun (chr19)")
        ax.set_xscale("log")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Per-seed lines
        for seed in thu["seed"].unique():
            sub = thu[thu["seed"] == seed].sort_values("nrun")
            ax.plot(sub["nrun"], sub["MAE"], "o-", alpha=0.3, markersize=3,
                    color="tab:red")

    # Panel B: RIPHAMMER nrun sweep
    if os.path.exists(rip_file):
        rip = pd.read_csv(rip_file)
        for ct in ["C3", "C4"]:
            sub = rip[rip["method"].str.contains(ct)]
            summary = sub.groupby("n_runs").agg(
                MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
            ).reset_index()
            color = "tab:blue" if ct == "C3" else "tab:green"
            axes[1].errorbar(summary["n_runs"], summary["MAE_mean"],
                             yerr=summary["MAE_std"], marker="o", capsize=3,
                             color=color, label=f"RIPHAMMER {ct}")

        axes[1].set_xlabel("n_runs (restarts)")
        axes[1].set_ylabel("MAE")
        axes[1].set_title("RIPHAMMER: MAE vs n_runs (full genome)")
        axes[1].set_xscale("log")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    outpath = os.path.join(OUTDIR, "nrun_sweep_comparison.png")
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    print(f"Saved: {outpath}")
    plt.close()


if __name__ == "__main__":
    main()
