#!/usr/bin/env python3
"""Round 4: Comprehensive analysis and figure generation.

Reads all Round 4 results and produces:
  - Summary tables with statistics
  - Paired t-tests against THUNDER
  - Figures for paper

Usage:
  python -I src/round4_analysis.py --results-dir results/round4
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats


def load_results(results_dir):
    dfs = {}
    paths = {
        "screening": os.path.join(results_dir, "screening_v2", "screening_chr19.csv"),
        "thunder_r": os.path.join(results_dir, "screening_v2", "thunder_r_benchmark_chr19.csv"),
        "exchange": os.path.join(results_dir, "thunder_exchange", "exchange_chr19.csv"),
        "fullgenome": os.path.join(results_dir, "fullgenome", "fullgenome_validation.csv"),
        "final_test": os.path.join(results_dir, "final_test", "final_test.csv"),
        "ablation": os.path.join(results_dir, "ablation", "ablation.csv"),
        "robustness": os.path.join(results_dir, "robustness", "robustness.csv"),
    }
    for name, path in paths.items():
        if os.path.exists(path):
            dfs[name] = pd.read_csv(path)
            idx_col = "seed" if "seed" in dfs[name].columns else "repeat"
            print(f"  {name}: {len(dfs[name])} rows, "
                  f"{dfs[name][idx_col].nunique()} {idx_col}s")
        else:
            print(f"  {name}: NOT FOUND ({path})")
    return dfs


def summarize(df, title=""):
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
        r_std=("mean_pearson_r", "std"),
        time_mean=("elapsed_seconds", "mean"),
        n=("MAE", "count"),
    ).sort_values("MAE_mean")
    if title:
        print(f"\n{'='*80}")
        print(f" {title}")
        print(f"{'='*80}")
    print(f"\n{'Method':42s} {'MAE':>15s} {'r':>15s} {'Time':>8s} {'n':>3s}")
    print("-" * 88)
    for name, row in summary.iterrows():
        n = int(row["n"])
        if n > 1 and not np.isnan(row["MAE_std"]):
            mae = f"{row['MAE_mean']:.4f}±{row['MAE_std']:.4f}"
            r = f"{row['r_mean']:.4f}±{row['r_std']:.4f}"
        else:
            mae = f"{row['MAE_mean']:.4f}"
            r = f"{row['r_mean']:.4f}"
        t = f"{row['time_mean']:.1f}s"
        print(f"{name:42s} {mae:>15s} {r:>15s} {t:>8s} {n:3d}")
    return summary


def paired_tests(df, ref_method, test_methods):
    idx_col = "seed" if "seed" in df.columns else "repeat"
    ref = df[df["method"] == ref_method].set_index(idx_col)["MAE"]
    if len(ref) < 3:
        print(f"  {ref_method}: only {len(ref)} repeats, skipping tests")
        return
    print(f"\nPaired t-tests vs {ref_method} (MAE={ref.mean():.4f}±{ref.std():.4f}):")
    for name in test_methods:
        test = df[df["method"] == name].set_index(idx_col)["MAE"]
        common = ref.index.intersection(test.index)
        if len(common) < 3:
            continue
        diff = test.loc[common].values - ref.loc[common].values
        t_stat, p_val = stats.ttest_rel(test.loc[common].values,
                                         ref.loc[common].values)
        wins = (diff < 0).sum()
        marker = "***" if p_val < 0.001 else "**" if p_val < 0.01 else \
                 "*" if p_val < 0.05 else ""
        print(f"  {name:42s}: Δ={diff.mean():+.4f}, "
              f"t={t_stat:+.3f}, p={p_val:.4f}{marker}, wins={wins}/{len(common)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/round4")
    args = parser.parse_args()

    print("Loading Round 4 results...")
    dfs = load_results(args.results_dir)

    if "screening" in dfs:
        s = summarize(dfs["screening"], "CHR19 SCREENING (5 repeats)")
        top = list(s.head(10).index)
        paired_tests(dfs["screening"], "THUNDER_py_fixed", top)

    if "thunder_r" in dfs:
        summarize(dfs["thunder_r"], "THUNDER R BENCHMARK (chr19)")
        all_chr19 = pd.concat([
            dfs["screening"][dfs["screening"]["method"].isin([
                "S5_consFS+KL_5run_best", "THUNDER_py_fixed",
                "S4_bw5_ent+KL_15pct"
            ])],
            dfs["thunder_r"],
        ], ignore_index=True)
        paired_tests(all_chr19, "THUNDER_R_nrun30",
                     ["S5_consFS+KL_5run_best", "THUNDER_py_fixed",
                      "THUNDER_R_nrun1", "S4_bw5_ent+KL_15pct"])

    if "exchange" in dfs:
        summarize(dfs["exchange"], "THUNDER EXCHANGE EXPERIMENTS (chr19)")

    if "fullgenome" in dfs:
        s = summarize(dfs["fullgenome"], "FULL-GENOME VALIDATION")
        top = list(s.head(10).index)
        paired_tests(dfs["fullgenome"], "THUNDER_py_fixed", top)

    if "final_test" in dfs:
        s = summarize(dfs["final_test"], "FINAL TEST (held-out seeds 10000-19000)")
        top = list(s.head(10).index)
        paired_tests(dfs["final_test"], "THUNDER_py", top)

    if "ablation" in dfs:
        summarize(dfs["ablation"], "ABLATION STUDY (full genome)")

    if "robustness" in dfs:
        df = dfs["robustness"]
        for nl in sorted(df["noise_level"].unique()):
            sub = df[df["noise_level"] == nl]
            summarize(sub, f"NOISE ROBUSTNESS — {nl*100:.0f}% noise (chr19)")

    print("\n" + "=" * 80)
    print(" ROUND 4 CONCLUSION")
    print("=" * 80)
    if "fullgenome" in dfs:
        df = dfs["fullgenome"]
        best = df.groupby("method")["MAE"].mean().idxmin()
        best_mae = df[df["method"] == best]["MAE"].mean()
        print(f"\n  Validation best: {best} (MAE={best_mae:.4f})")
        if "THUNDER_py_fixed" in df["method"].values:
            thd = df[df["method"] == "THUNDER_py_fixed"]["MAE"].mean()
            improv = (1 - best_mae / thd) * 100
            print(f"  vs THUNDER Python: {improv:+.1f}% improvement")
    if "final_test" in dfs:
        df = dfs["final_test"]
        best = df.groupby("method")["MAE"].mean().idxmin()
        best_mae = df[df["method"] == best]["MAE"].mean()
        print(f"\n  Final test best: {best} (MAE={best_mae:.4f})")
        if "THUNDER_py" in df["method"].values:
            thd = df[df["method"] == "THUNDER_py"]["MAE"].mean()
            improv = (1 - best_mae / thd) * 100
            print(f"  vs THUNDER Python: {improv:+.1f}% improvement")
    print()


if __name__ == "__main__":
    main()
