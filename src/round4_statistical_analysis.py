#!/usr/bin/env python3
"""Round 4: Statistical analysis and comparison tables.

Aggregates all Round 4 results and produces:
  - Method ranking tables (screening, full-genome, final test)
  - Paired comparisons (Wilcoxon signed-rank)
  - Computational efficiency comparison
  - Summary statistics for the manuscript

Usage:
  python -I src/round4_statistical_analysis.py --results-dir results/round4
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats


def load_all_results(results_dir):
    """Load all available Round 4 CSVs."""
    data = {}

    screening = os.path.join(results_dir, "screening", "screening_chr19.csv")
    if os.path.exists(screening):
        data["screening"] = pd.read_csv(screening)

    exchange = os.path.join(results_dir, "thunder_exchange", "exchange_chr19.csv")
    if os.path.exists(exchange):
        data["exchange"] = pd.read_csv(exchange)

    for path in [
        os.path.join(results_dir, "fullgenome", "fullgenome_validation.csv"),
        os.path.join(results_dir, "fullgenome_validation", "fullgenome_validation.csv"),
    ]:
        if os.path.exists(path):
            data["fullgenome"] = pd.read_csv(path)
            break

    final = os.path.join(results_dir, "final_test", "final_test.csv")
    if os.path.exists(final):
        data["final_test"] = pd.read_csv(final)

    thunder_r = os.path.join(results_dir, "screening_v2", "thunder_r_benchmark_chr19.csv")
    if os.path.exists(thunder_r):
        data["thunder_r"] = pd.read_csv(thunder_r)

    # thunder_nrun_sweep.csv has different column schema, skip for now

    return data


def summarize_dataset(df, label, seed_col="repeat"):
    """Print summary table for a dataset."""
    if seed_col not in df.columns:
        seed_col = "seed" if "seed" in df.columns else "repeat"

    summary = df.groupby("method").agg(
        n=(seed_col, "count"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        MAE_median=("MAE", "median"),
        r_mean=("mean_pearson_r", "mean"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")

    print(f"\n{'='*70}")
    print(f"{label} (n={len(df)} rows, {df[seed_col].nunique()} repeats)")
    print(f"{'='*70}")
    print(summary.to_string())
    return summary


def paired_comparison(df, method_a, method_b, seed_col="repeat"):
    """Wilcoxon signed-rank test for paired comparison."""
    if seed_col not in df.columns:
        seed_col = "seed" if "seed" in df.columns else "repeat"

    da = df[df["method"] == method_a].set_index(seed_col)["MAE"]
    db = df[df["method"] == method_b].set_index(seed_col)["MAE"]
    common = da.index.intersection(db.index)
    if len(common) < 3:
        return None
    a_vals = da.loc[common].values
    b_vals = db.loc[common].values
    diff = a_vals - b_vals
    try:
        stat, pval = stats.wilcoxon(diff, alternative="two-sided")
    except ValueError:
        stat, pval = np.nan, np.nan

    return {
        "method_a": method_a, "method_b": method_b,
        "n_pairs": len(common),
        "mean_diff": np.mean(diff),
        "median_diff": np.median(diff),
        "wilcoxon_stat": stat, "wilcoxon_p": pval,
        "a_wins": int((diff < 0).sum()),
        "b_wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/round4")
    args = parser.parse_args()

    data = load_all_results(args.results_dir)
    print(f"Loaded datasets: {list(data.keys())}")

    for key, df in data.items():
        summarize_dataset(df, key)

    # Paired comparisons
    if "screening" in data:
        df = data["screening"]
        methods_to_compare = [
            "S5_consFS+KL_5run_best", "S4_bw5_ent+KL_15pct",
            "THUNDER_py_fixed", "B2_R3best_FS_ent_KL30",
            "S3_ent+KL_5pct", "B0_StdNMF_Frob", "B1_RIPHAMMER",
        ]
        existing = [m for m in methods_to_compare if m in df["method"].values]

        print(f"\n{'='*70}")
        print("Paired comparisons (chr19 screening)")
        print(f"{'='*70}")
        for i, ma in enumerate(existing):
            for mb in existing[i+1:]:
                r = paired_comparison(df, ma, mb)
                if r:
                    sig = "***" if r["wilcoxon_p"] < 0.001 else \
                          "**" if r["wilcoxon_p"] < 0.01 else \
                          "*" if r["wilcoxon_p"] < 0.05 else "ns"
                    print(f"  {r['method_a']:35s} vs {r['method_b']:35s}: "
                          f"diff={r['mean_diff']:.5f} p={r['wilcoxon_p']:.4f} {sig} "
                          f"({r['a_wins']}-{r['b_wins']}-{r['ties']})")

    # Full-genome comparisons
    if "fullgenome" in data:
        df = data["fullgenome"]
        methods_fg = df["method"].unique()
        seed_col = "seed" if "seed" in df.columns else "repeat"
        print(f"\n{'='*70}")
        print("Paired comparisons (full-genome)")
        print(f"{'='*70}")
        for i, ma in enumerate(methods_fg):
            for mb in methods_fg[i+1:]:
                r = paired_comparison(df, ma, mb, seed_col)
                if r and r["wilcoxon_p"] < 0.1:
                    sig = "***" if r["wilcoxon_p"] < 0.001 else \
                          "**" if r["wilcoxon_p"] < 0.01 else \
                          "*" if r["wilcoxon_p"] < 0.05 else "."
                    print(f"  {r['method_a']:35s} vs {r['method_b']:35s}: "
                          f"diff={r['mean_diff']:.5f} p={r['wilcoxon_p']:.4f} {sig}")

    # Efficiency
    print(f"\n{'='*70}")
    print("Computational efficiency")
    print(f"{'='*70}")
    for key in ["screening", "fullgenome"]:
        if key in data:
            df = data[key]
            eff = df.groupby("method").agg(
                MAE_mean=("MAE", "mean"),
                time_mean=("elapsed_seconds", "mean"),
            ).sort_values("MAE_mean")
            eff["efficiency"] = 1.0 / (eff["MAE_mean"] * eff["time_mean"])
            print(f"\n  {key}:")
            print(eff[["MAE_mean", "time_mean", "efficiency"]].to_string())


if __name__ == "__main__":
    main()
