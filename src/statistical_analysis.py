#!/usr/bin/env python3
"""Statistical analysis for additional experiments (§6).

Computes paired comparisons, effect sizes, and confidence intervals.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats


def paired_comparison(a, b, name_a, name_b, metric="MAE"):
    """Wilcoxon signed-rank test for paired observations."""
    a, b = np.array(a), np.array(b)
    valid = ~(np.isnan(a) | np.isnan(b))
    a, b = a[valid], b[valid]
    n = len(a)

    if n < 5:
        return {"n": n, "note": "too few observations for paired test"}

    diff = a - b
    stat, p = stats.wilcoxon(diff, alternative='two-sided')
    effect_r = stat / (n * (n + 1) / 2)

    ci_lo, ci_hi = np.percentile(diff, [2.5, 97.5])
    boot_diffs = []
    rng = np.random.RandomState(42)
    for _ in range(10000):
        idx = rng.choice(n, n, replace=True)
        boot_diffs.append(np.median(diff[idx]))
    boot_ci = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "metric": metric,
        "comparison": f"{name_a} vs {name_b}",
        "n": n,
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "wilcoxon_stat": float(stat),
        "wilcoxon_p": float(p),
        "effect_r": float(effect_r),
        "ci_95_percentile": [float(ci_lo), float(ci_hi)],
        "ci_95_bootstrap": [float(boot_ci[0]), float(boot_ci[1])],
    }


def cohens_d(a, b):
    """Cohen's d effect size."""
    a, b = np.array(a), np.array(b)
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    if pooled_std == 0:
        return float('nan')
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def summarize_permutation_tests(hungarian_dir):
    """Aggregate permutation test results."""
    results = []
    for jf in sorted(glob.glob(os.path.join(hungarian_dir, "permtest_*.json"))):
        with open(jf) as f:
            d = json.load(f)
        results.append({
            "dataset": d["dataset"],
            "K": d["K"],
            "M": d["M"],
            "n_perms": d.get("actual_n_permutations", d.get("n_permutations")),
            "exact": d.get("is_exact", False),
            "observed_mae": d["observed"]["MAE"],
            "observed_r": d["observed"]["mean_r"],
            "null_mae_mean": d["null_mae"]["mean"],
            "null_r_mean": d["null_r"]["mean"],
            "p_mae": d["p_value_mae"],
            "p_r": d["p_value_r"],
        })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="output/additional_experiments")
    args = parser.parse_args()

    report = {}

    # 1. Permutation tests summary
    hungarian_dir = os.path.join(args.outdir, "phase2_hungarian")
    perm_df = summarize_permutation_tests(hungarian_dir)
    if len(perm_df) > 0:
        print("=== Permutation Test Summary ===")
        print(perm_df.to_string(index=False))
        report["permutation_tests"] = perm_df.to_dict(orient="records")
    else:
        print("No permutation test results")

    # 2. THUNDER unified comparison
    thunder_dir = os.path.join(args.outdir, "thunder_unified")
    summary_path = os.path.join(thunder_dir, "summary.csv")
    if os.path.exists(summary_path):
        print("\n=== THUNDER Unified Comparison ===")
        df = pd.read_csv(summary_path)
        print(df.to_string(index=False))
        report["thunder_unified"] = df.to_dict(orient="records")

    nnls_path = os.path.join(thunder_dir, "nnls_reconstruction.json")
    if os.path.exists(nnls_path):
        print("\n=== NNLS Reconstruction Summary ===")
        with open(nnls_path) as f:
            nnls = json.load(f)
        for key in sorted(nnls.keys()):
            vals = [x for x in nnls[key] if x is not None]
            if vals:
                print(f"  {key}: median={np.median(vals):.4f}, "
                      f"mean={np.mean(vals):.4f}, n={len(vals)}")
        report["nnls_reconstruction"] = nnls

    # 3. Reference-free results
    reffree_path = os.path.join(args.outdir, "phase3_reffree", "results.csv")
    if os.path.exists(reffree_path):
        print("\n=== Reference-free Comparison ===")
        df = pd.read_csv(reffree_path)

        for cond in df["condition"].unique():
            cdf = df[df["condition"] == cond]
            print(f"\n  Condition: {cond}")
            for method in cdf["method"].unique():
                mdf = cdf[cdf["method"] == method]
                print(f"    {method}: MAE={mdf['MAE'].mean():.4f}±{mdf['MAE'].std():.4f}, "
                      f"r={mdf['mean_pearson_r'].mean():.4f}±{mdf['mean_pearson_r'].std():.4f}")

        # Paired comparisons within conditions
        print("\n  Paired comparisons:")
        for cond in ["C_reffree", "ablation"]:
            cdf = df[df["condition"] == cond]
            riph = cdf[cdf["method"] == "RIPHAMMER"]
            std = cdf[cdf["method"] == "StdNMF"]
            if len(riph) >= 5 and len(std) >= 5:
                # Match by repeat/M
                for M in riph.get("M", pd.Series()).unique():
                    r_m = riph[riph["M"] == M]["MAE"].values
                    s_m = std[std["M"] == M]["MAE"].values
                    if len(r_m) >= 5 and len(s_m) >= 5:
                        res = paired_comparison(r_m, s_m, "RIPHAMMER", "StdNMF",
                                                f"MAE@{cond}_{M}")
                        print(f"    {res['comparison']} ({res['metric']}): "
                              f"p={res.get('wilcoxon_p', 'N/A'):.4f}")

        report["reffree"] = df.to_dict(orient="records")

    # 4. Split-half results
    for dataset in ["gage_seq", "droplet_merged"]:
        sh_path = os.path.join(args.outdir, "phase5_splitcell", dataset,
                               "split_half_results.csv")
        if os.path.exists(sh_path):
            print(f"\n=== Split-half: {dataset} ===")
            df = pd.read_csv(sh_path)
            for col in df.select_dtypes(include=[np.number]).columns:
                vals = df[col].dropna()
                if len(vals) > 0:
                    print(f"  {col}: median={vals.median():.4f}, "
                          f"mean={vals.mean():.4f}±{vals.std():.4f}")

    # Save
    out_path = os.path.join(args.outdir, "statistical_summary.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
