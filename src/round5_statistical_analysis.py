#!/usr/bin/env python3
"""Round 5: Statistical analysis framework.

Implements proper paired comparisons (Wilcoxon signed-rank)
on matched seeds, correcting Round 4's unpaired approach.

Usage:
  python -I src/round5_statistical_analysis.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

OUTDIR = "results/round5/statistics"


def paired_analysis_round4():
    """Section 1.4: Paired comparison on validation seeds 5000-9000."""
    fg = pd.read_csv("results/round4/fullgenome/fullgenome_validation_final.csv")
    tr = pd.read_csv("results/round4/thunder_r_fullgenome/thunder_r_fullgenome.csv")

    fg["seed"] = fg["repeat"] * 1000 + 5000
    seeds = [5000, 6000, 7000, 8000, 9000]

    thunder5 = tr[tr["method"] == "THUNDER_R_nrun5"].set_index("seed")["MAE"]
    thunder1 = tr[tr["method"] == "THUNDER_R_nrun1"].set_index("seed")["MAE"]

    methods = sorted(fg["method"].unique())
    results = []

    print("=" * 80)
    print("Section 1.4: Paired comparison (Wilcoxon signed-rank)")
    print("Reference: THUNDER_R_nrun5")
    print("=" * 80)

    for method in methods:
        mdf = fg[fg["method"] == method].set_index("seed")["MAE"]
        common_seeds = sorted(set(mdf.index) & set(thunder5.index))
        if len(common_seeds) < 5:
            continue

        m_arr = np.array([mdf[s] for s in common_seeds])
        t_arr = np.array([thunder5[s] for s in common_seeds])
        diff = m_arr - t_arr

        stat, p = stats.wilcoxon(m_arr, t_arr)
        wins = int((m_arr < t_arr).sum())

        sign_test_p = stats.binomtest(wins, len(common_seeds), 0.5).pvalue

        result = {
            "method": method,
            "n_seeds": len(common_seeds),
            "mean_MAE": float(m_arr.mean()),
            "std_MAE": float(m_arr.std()),
            "thunder5_mean_MAE": float(t_arr.mean()),
            "mean_diff": float(diff.mean()),
            "wins": wins,
            "losses": len(common_seeds) - wins,
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(p),
            "sign_test_p": float(sign_test_p),
        }
        results.append(result)

        print(f"\n{method}")
        print(f"  MAE: {m_arr.mean():.5f} ± {m_arr.std():.5f}")
        print(f"  vs THUNDER_R_nrun5: {t_arr.mean():.5f} ± {t_arr.std():.5f}")
        print(f"  Diff: {diff.mean():+.5f} (wins={wins}/{len(common_seeds)})")
        print(f"  Wilcoxon p={p:.4f}, Sign test p={sign_test_p:.4f}")
        for s in common_seeds:
            marker = "<<" if mdf[s] < thunder5[s] else "  "
            print(f"    seed {s}: {mdf[s]:.5f} vs {thunder5[s]:.5f} "
                  f"(diff={mdf[s]-thunder5[s]:+.5f}) {marker}")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUTDIR, "paired_comparison_round4.csv"), index=False)
    print(f"\nSaved to {OUTDIR}/paired_comparison_round4.csv")

    # Key finding
    print("\n" + "=" * 80)
    print("KEY FINDING: With n=5 seeds, minimum Wilcoxon p = 0.0625")
    print("Cannot achieve significance at α=0.05. Need n≥6 for p<0.05.")
    print("Round 5 final test with seeds 20000-39000 (n=20) will enable proper testing.")
    print("=" * 80)

    return df


def effect_size_analysis():
    """Compute effect sizes for power analysis."""
    fg = pd.read_csv("results/round4/fullgenome/fullgenome_validation_final.csv")
    tr = pd.read_csv("results/round4/thunder_r_fullgenome/thunder_r_fullgenome.csv")

    fg["seed"] = fg["repeat"] * 1000 + 5000
    seeds = [5000, 6000, 7000, 8000, 9000]

    thunder5 = tr[tr["method"] == "THUNDER_R_nrun5"].set_index("seed")["MAE"]
    consfs = fg[fg["method"] == "ConsFS+KL_5run_best_30pct"].set_index("seed")["MAE"]

    c_arr = np.array([consfs[s] for s in seeds])
    t_arr = np.array([thunder5[s] for s in seeds])
    diff = c_arr - t_arr

    cohen_d = diff.mean() / diff.std()

    print("\n=== Effect Size Analysis ===")
    print(f"Mean difference: {diff.mean():.5f}")
    print(f"SD of differences: {diff.std():.5f}")
    print(f"Cohen's d (paired): {cohen_d:.3f}")
    print(f"Interpretation: {'negligible' if abs(cohen_d) < 0.2 else 'small' if abs(cohen_d) < 0.5 else 'medium' if abs(cohen_d) < 0.8 else 'large'}")

    # Power analysis for different sample sizes
    from scipy.stats import norm
    alpha = 0.05
    print(f"\nPower analysis (one-sided α={alpha}, Cohen's d={cohen_d:.3f}):")
    for n in [5, 10, 15, 20, 30, 50]:
        z_alpha = norm.ppf(1 - alpha)
        ncp = abs(cohen_d) * np.sqrt(n)
        power = 1 - norm.cdf(z_alpha - ncp)
        print(f"  n={n:3d}: power={power:.3f}")

    return cohen_d


def round5_consensus_analysis():
    """Section 4: Consensus validation analysis."""
    csv = "results/round5/fullgenome_validation/fullgenome_consensus.csv"
    if not os.path.exists(csv):
        print("\nRound 5 consensus results not yet available.")
        return

    df = pd.read_csv(csv)
    seeds = sorted(df["seed"].unique())

    print("\n" + "=" * 80)
    print("ROUND 5: Consensus Validation Analysis")
    print("=" * 80)

    # C3 vs C0 (paired)
    c3 = df[df["method"] == "C3_trimmed_mean"].set_index("seed")["MAE"]
    c0 = df[df["method"] == "C0_best_of_N"].set_index("seed")["MAE"]

    c3_arr = np.array([c3[s] for s in seeds])
    c0_arr = np.array([c0[s] for s in seeds])
    diff = c3_arr - c0_arr

    print(f"\nC3 (trimmed mean) vs C0 (best-of-N), n={len(seeds)}")
    print(f"  C3: {c3_arr.mean():.5f} ± {c3_arr.std():.5f}")
    print(f"  C0: {c0_arr.mean():.5f} ± {c0_arr.std():.5f}")

    if len(seeds) >= 5:
        stat, p = stats.wilcoxon(c3_arr, c0_arr, alternative='less')
        print(f"  Wilcoxon (C3 < C0): stat={stat}, p={p:.4f}")
    wins = int((c3_arr < c0_arr).sum())
    print(f"  Wins: {wins}/{len(seeds)}")

    if np.std(diff) > 0:
        d = -diff.mean() / np.std(diff)
        print(f"  Cohen's d (improvement): {d:.3f}")

    # Compare with THUNDER R reference
    thunder_mae = 0.031  # Round 4 THUNDER R nrun=5 mean
    print(f"\n  vs THUNDER R nrun=5 (reference MAE={thunder_mae:.3f}):")
    print(f"  C3 improvement: {(thunder_mae - c3_arr.mean()) / thunder_mae * 100:.1f}%")

    # Per-seed table
    print("\n  Per-seed detail:")
    for s in seeds:
        marker = "<<" if c3[s] < c0[s] else "  "
        print(f"    seed {s}: C3={c3[s]:.5f} C0={c0[s]:.5f} "
              f"(diff={c3[s]-c0[s]:+.5f}) {marker}")

    # Save
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
    ).sort_values("MAE_mean")
    summary.to_csv(os.path.join(OUTDIR, "round5_consensus_summary.csv"))
    print(f"\nSaved to {OUTDIR}/round5_consensus_summary.csv")


def round5_ablation_analysis():
    """Section 3: Multi-seed ablation analysis."""
    csv = "results/round5/corrected_ablation/corrected_ablation.csv"
    if not os.path.exists(csv):
        print("\nAblation results not yet available.")
        return

    df = pd.read_csv(csv)
    n_seeds = df["seed"].nunique()
    print(f"\n{'='*80}")
    print(f"ROUND 5: Corrected Ablation Analysis ({n_seeds} seeds)")
    print("=" * 80)

    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
        time_mean=("elapsed_seconds", "mean"),
        n_seeds=("seed", "nunique"),
    ).sort_values("MAE_mean")

    baseline_mae = summary.loc["Full_bw5_FS15_FrobKL", "MAE_mean"]
    summary["improvement_pct"] = (
        (summary["MAE_mean"] - baseline_mae) / baseline_mae * 100
    )

    print(f"\nBaseline (Full_bw5_FS15_FrobKL): MAE={baseline_mae:.5f}")
    print(f"\n{'Method':35s} {'MAE mean±std':18s} {'r':8s} {'Δ%':8s} {'Time':8s}")
    print("-" * 80)
    for method, row in summary.iterrows():
        print(f"  {method:33s} {row.MAE_mean:.5f}±{row.MAE_std:.5f} "
              f"{row.r_mean:.4f} {row.improvement_pct:+6.1f}% "
              f"{row.time_mean:6.1f}s")

    summary.to_csv(os.path.join(OUTDIR, "ablation_summary.csv"))
    print(f"\nSaved to {OUTDIR}/ablation_summary.csv")

    # Paired tests: each ablation vs baseline
    if n_seeds >= 5:
        print(f"\nPaired Wilcoxon tests (each vs Full_bw5_FS15_FrobKL):")
        base = df[df.method == "Full_bw5_FS15_FrobKL"].set_index("seed")["MAE"]
        seeds = sorted(base.index)
        paired_results = []
        for method in summary.index:
            if method == "Full_bw5_FS15_FrobKL":
                continue
            mdf = df[df.method == method].set_index("seed")["MAE"]
            common = sorted(set(mdf.index) & set(seeds))
            if len(common) < 5:
                continue
            m_arr = np.array([mdf[s] for s in common])
            b_arr = np.array([base[s] for s in common])
            stat, p = stats.wilcoxon(m_arr, b_arr)
            d = (m_arr.mean() - b_arr.mean()) / np.std(m_arr - b_arr) \
                if np.std(m_arr - b_arr) > 0 else 0
            paired_results.append({
                "method": method, "p_value": p, "cohens_d": d,
                "mean_diff": m_arr.mean() - b_arr.mean(),
            })
            sig = "*" if p < 0.05 else " "
            print(f"  {method:33s}: p={p:.4f} d={d:+.3f} {sig}")

        pd.DataFrame(paired_results).to_csv(
            os.path.join(OUTDIR, "ablation_paired_tests.csv"), index=False)

    return summary


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    try:
        paired_analysis_round4()
    except Exception as e:
        print(f"Round 4 analysis skipped: {e}")
    try:
        effect_size_analysis()
    except Exception as e:
        print(f"Effect size analysis skipped: {e}")
    round5_consensus_analysis()
    round5_ablation_analysis()


if __name__ == "__main__":
    main()
