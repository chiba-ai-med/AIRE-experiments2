#!/usr/bin/env python3
"""§7: Statistical audit for Round 2 results.

Computes proper Wilcoxon signed-rank p-values and effect sizes
for all paired comparisons.

Usage:
  python -I src/round2_statistics.py --results-dir results --outdir results/statistics
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

np.set_printoptions(precision=6)


def _load_reffree_df(results_dir):
    """Load and merge RIPHAMMER+StdNMF and THUNDER CSVs."""
    path = os.path.join(results_dir, "reference_free", "reffree_comparison.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    thunder_path = os.path.join(results_dir, "reference_free_thunder", "reffree_comparison.csv")
    if os.path.exists(thunder_path):
        df_t = pd.read_csv(thunder_path)
        thunder_rows = df_t[df_t["method"] == "THUNDER"]
        if len(thunder_rows) > 0:
            df = pd.concat([df, thunder_rows], ignore_index=True)
    return df


def _paired_wilcoxon(df, M, alpha, method_a, method_b, metric="MAE", alt="less"):
    sub = df[(df["M"] == M) & (df["alpha"] == alpha)]
    a = sub[sub["method"] == method_a].sort_values("repeat")
    b = sub[sub["method"] == method_b].sort_values("repeat")
    if len(a) == 0 or len(b) == 0:
        return None
    common = set(a["repeat"]) & set(b["repeat"])
    if len(common) < 3:
        return None
    a_vals = a[a["repeat"].isin(common)][metric].values
    b_vals = b[b["repeat"].isin(common)][metric].values
    n = len(a_vals)
    diff = b_vals - a_vals
    if np.all(diff == 0):
        p = 1.0
    else:
        try:
            stat, p = wilcoxon(a_vals, b_vals, alternative=alt)
        except ValueError:
            p = np.nan
    effect_d = np.mean(diff) / np.std(diff) if np.std(diff) > 0 else 0
    return {
        "M": M, "alpha": alpha, "n_pairs": n,
        f"{method_a}_MAE_mean": np.mean(a_vals),
        f"{method_b}_MAE_mean": np.mean(b_vals),
        "mean_diff": np.mean(diff),
        "wilcoxon_p": p,
        "min_possible_p": 2 / (2 ** n),
        "effect_size_d": effect_d,
    }


def audit_reffree(results_dir):
    """§1: Reference-free comparison statistics."""
    df = _load_reffree_df(results_dir)
    if df is None:
        print(f"  Skipping §1 stats: data not found")
        return None

    rows = []
    for M in sorted(df["M"].unique()):
        for alpha in sorted(df["alpha"].unique()):
            r = _paired_wilcoxon(df, M, alpha, "RIPHAMMER", "StdNMF")
            if r:
                r["comparison"] = "RIPHAMMER_vs_StdNMF"
                rows.append(r)
            r2 = _paired_wilcoxon(df, M, alpha, "RIPHAMMER", "THUNDER")
            if r2:
                r2["comparison"] = "RIPHAMMER_vs_THUNDER"
                rows.append(r2)

    if rows:
        return pd.DataFrame(rows)
    return None


def audit_purefree(results_dir):
    """§2: Pure-free reconstruction statistics."""
    path = os.path.join(results_dir, "contact_reconstruction", "purefree_reconstruction.csv")
    if not os.path.exists(path):
        print(f"  Skipping §2 stats: {path} not found")
        return None

    df = pd.read_csv(path)
    reffree = df[df["condition"] == "reffree"]
    rows = []

    for metric in ["insul_r", "tad_f1", "contact_r"]:
        rh = reffree[reffree["method"] == "RIPHAMMER"][metric].dropna().values
        sn = reffree[reffree["method"] == "StdNMF"][metric].dropna().values

        n = min(len(rh), len(sn))
        if n < 3:
            continue

        rh = rh[:n]
        sn = sn[:n]

        try:
            stat, p = wilcoxon(rh, sn, alternative="greater")
        except ValueError:
            p = np.nan

        rows.append({
            "comparison": "RIPHAMMER_vs_StdNMF_purefree",
            "metric": metric, "n_pairs": n,
            "riphammer_mean": np.mean(rh),
            "stdnmf_mean": np.mean(sn),
            "wilcoxon_p": p,
            "min_possible_p": 2 / (2 ** n),
        })

    if rows:
        return pd.DataFrame(rows)
    return None


def audit_distance_range(results_dir):
    """§5: Distance-range NMF statistics."""
    path = os.path.join(results_dir, "band_mechanism", "distance_range_nmf.csv")
    if not os.path.exists(path):
        print(f"  Skipping §5 stats: {path} not found")
        return None

    df = pd.read_csv(path)
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "range": row["range"],
            "stdnmf_MAE": row["stdnmf_MAE"],
            "riphammer_MAE": row["riphammer_MAE"],
            "improvement": row["stdnmf_MAE"] - row["riphammer_MAE"],
            "pct_improvement": (row["stdnmf_MAE"] - row["riphammer_MAE"]) / row["stdnmf_MAE"] * 100,
        })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--outdir", default="results/statistics")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=== §7: Statistical Audit ===")

    # §1 Reference-free
    print("\n--- §1: Reference-free comparison ---")
    df1 = audit_reffree(args.results_dir)
    if df1 is not None:
        df1.to_csv(os.path.join(args.outdir, "reffree_wilcoxon.csv"), index=False)
        print(df1.to_string(index=False))
    else:
        print("  No data available yet")

    # §2 Pure-free
    print("\n--- §2: Pure-free reconstruction ---")
    df2 = audit_purefree(args.results_dir)
    if df2 is not None:
        df2.to_csv(os.path.join(args.outdir, "purefree_wilcoxon.csv"), index=False)
        print(df2.to_string(index=False))
    else:
        print("  No data available yet")

    # §5 Distance range
    print("\n--- §5: Distance-range improvement ---")
    df5 = audit_distance_range(args.results_dir)
    if df5 is not None:
        df5.to_csv(os.path.join(args.outdir, "distance_range_improvement.csv"), index=False)
        print(df5.to_string(index=False))
    else:
        print("  No data available yet")

    print("\nNote: With n=10 paired observations, min possible two-sided exact p = 0.001953")
    print("Note: With n=5 paired observations, min possible two-sided exact p = 0.0625")


if __name__ == "__main__":
    main()
