#!/usr/bin/env python3
"""Plot results from additional experiments.

Creates:
  1. Hungarian permutation test histograms
  2. Reference-free comparison (Condition A/B/C)
  3. Sample size dependence
  4. Ablation study
  5. Split-half contact map validation

Usage:
  python src/plot_additional_experiments.py --outdir output/additional_experiments
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

METHOD_COLORS = {
    'RIPHAMMER': '#2196F3',
    'StdNMF': '#4CAF50',
    'Standard NMF': '#4CAF50',
    'THUNDER': '#FF9800',
}


def plot_permutation_tests(hungarian_dir, plot_dir):
    """Plot permutation test null distributions."""
    datasets = []
    for jf in sorted(glob.glob(os.path.join(hungarian_dir, "permtest_*.json"))):
        with open(jf) as f:
            datasets.append(json.load(f))

    if not datasets:
        print("  No permutation test results found")
        return

    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 4 * len(datasets)))
    if len(datasets) == 1:
        axes = axes[np.newaxis, :]

    for i, d in enumerate(datasets):
        name = d["dataset"]
        K = d["K"]
        M = d["M"]

        npz_path = os.path.join(hungarian_dir, f"permtest_{name}_null.npz")
        if os.path.exists(npz_path):
            null_data = np.load(npz_path)
            null_rs = null_data["null_rs"]
            null_maes = null_data["null_maes"]
        else:
            null_rs = np.array([d["null_r"]["mean"]])
            null_maes = np.array([d["null_mae"]["mean"]])

        # Correlation histogram
        ax = axes[i, 0]
        ax.hist(null_rs, bins=50, alpha=0.7, color='#9E9E9E',
                label='Null distribution', density=True)
        obs_r = d["observed"]["mean_r"]
        ax.axvline(obs_r, color='#E53935', lw=2, ls='--',
                   label=f'Observed (r={obs_r:.3f})')
        ax.set_xlabel('Mean Pearson r')
        ax.set_ylabel('Density')
        ax.set_title(f'{name} (K={K}, M={M})\np = {d["p_value_r"]:.4f}')
        ax.legend(fontsize=9)

        # MAE histogram
        ax = axes[i, 1]
        ax.hist(null_maes, bins=50, alpha=0.7, color='#9E9E9E',
                label='Null distribution', density=True)
        obs_mae = d["observed"]["MAE"]
        ax.axvline(obs_mae, color='#E53935', lw=2, ls='--',
                   label=f'Observed (MAE={obs_mae:.3f})')
        if "baselines" in d and "uniform_1/K" in d["baselines"]:
            bl_mae = d["baselines"]["uniform_1/K"].get("MAE")
            if bl_mae is not None:
                ax.axvline(bl_mae, color='#1976D2', lw=1.5, ls=':',
                           label=f'Uniform 1/K (MAE={bl_mae:.3f})')
        ax.set_xlabel('MAE')
        ax.set_ylabel('Density')
        ax.set_title(f'{name} (K={K}, M={M})\np = {d["p_value_mae"]:.4f}')
        ax.legend(fontsize=9)

    fig.suptitle('Hungarian Matching Permutation Tests', fontweight='bold', y=1.02)
    plt.tight_layout()
    out = os.path.join(plot_dir, 'permutation_tests.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [saved] {out}")


def plot_reffree_comparison(reffree_dir, plot_dir):
    """Plot reference-free comparison results."""
    csv_path = os.path.join(reffree_dir, "results.csv")
    if not os.path.exists(csv_path):
        print("  No reference-free results found")
        return

    df = pd.read_csv(csv_path)

    # Condition A/B/C comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for cond_idx, (cond, label) in enumerate([
        ("A_semisupervised", "A: Semi-supervised\n(pure + NNLS)"),
        ("B_unsup_with_pure", "B: Unsupervised\n(pure in input)"),
        ("C_reffree", "C: Reference-free\n(mix only)"),
    ]):
        ax = axes[cond_idx]
        cond_df = df[df["condition"] == cond]

        for method in ["RIPHAMMER", "StdNMF"]:
            m_df = cond_df[cond_df["method"] == method]
            if cond == "C_reffree":
                for alpha in sorted(pd.to_numeric(m_df["alpha"], errors='coerce').dropna().unique()):
                    a_df = m_df[pd.to_numeric(m_df["alpha"], errors='coerce') == alpha]
                    grouped = a_df.groupby("M")["MAE"].agg(["mean", "std"]).reset_index()
                    color = METHOD_COLORS.get(method, '#000')
                    ls = {0.5: '--', 1.0: '-', 5.0: ':'}[float(alpha)]
                    ax.errorbar(grouped["M"], grouped["mean"], yerr=grouped["std"],
                                label=f'{method} α={alpha}', color=color,
                                ls=ls, marker='o', capsize=3)
            else:
                mae_val = m_df["MAE"].values[0] if len(m_df) > 0 else np.nan
                ax.axhline(mae_val, color=METHOD_COLORS.get(method, '#000'),
                           ls='--', alpha=0.7, label=f'{method} (MAE={mae_val:.3f})')

        ax.set_xlabel('Number of mixtures (M)' if cond == "C_reffree" else '')
        ax.set_ylabel('MAE')
        ax.set_title(label, fontweight='bold')
        ax.legend(fontsize=8, loc='upper right')
        ax.set_ylim(bottom=0)
        if cond == "C_reffree":
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle('Reference-free Performance Comparison', fontweight='bold', y=1.02)
    plt.tight_layout()
    out = os.path.join(plot_dir, 'reffree_comparison.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [saved] {out}")

    # M dependence
    reffree_df = df[df["condition"] == "C_reffree"]
    if len(reffree_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for metric_idx, (metric, ylabel) in enumerate([
            ("MAE", "MAE"), ("mean_pearson_r", "Mean Pearson r")
        ]):
            ax = axes[metric_idx]
            for method in ["RIPHAMMER", "StdNMF"]:
                m_df = reffree_df[reffree_df["method"] == method]
                for alpha in sorted(pd.to_numeric(m_df["alpha"], errors='coerce').dropna().unique()):
                    a_df = m_df[pd.to_numeric(m_df["alpha"], errors='coerce') == alpha]
                    grouped = a_df.groupby("M")[metric].agg(["mean", "std"]).reset_index()
                    color = METHOD_COLORS.get(method, '#000')
                    ls = {0.5: '--', 1.0: '-', 5.0: ':'}[float(alpha)]
                    ax.errorbar(grouped["M"], grouped["mean"], yerr=grouped["std"],
                                label=f'{method} α={alpha}', color=color,
                                ls=ls, marker='o', capsize=3)
            ax.set_xlabel('Number of mixtures (M)')
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        fig.suptitle('Sample Size Dependence (Reference-free, K=4)',
                     fontweight='bold', y=1.02)
        plt.tight_layout()
        out = os.path.join(plot_dir, 'sample_size_dependence.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [saved] {out}")


def plot_ablation(reffree_dir, plot_dir):
    """Plot ablation study results."""
    csv_path = os.path.join(reffree_dir, "results.csv")
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    abl_df = df[df["condition"] == "ablation"]
    if len(abl_df) == 0:
        print("  No ablation results found")
        return

    norm_methods = []
    for m in abl_df.get("normalization", pd.Series()).unique():
        if pd.notna(m):
            norm_methods.append(m)

    if not norm_methods:
        # Try method column for random_band variants
        abl_methods = abl_df["method"].unique()
        norm_methods = list(set([m.split("_seed")[0] if "seed" in m else m
                                 for m in abl_methods]))

    fig, ax = plt.subplots(figsize=(12, 6))

    norm_order = ["raw", "global_l1", "chrom_l1", "coarse_10", "coarse_5",
                  "coarse_2", "band_l1", "random_band"]

    present_norms = [n for n in norm_order if n in norm_methods]

    mae_means, mae_stds = [], []
    for norm in present_norms:
        if "normalization" in abl_df.columns:
            n_df = abl_df[abl_df["normalization"] == norm]
        else:
            n_df = abl_df[abl_df["method"].str.startswith(norm)]

        if len(n_df) > 0:
            mae_means.append(n_df["MAE"].mean())
            mae_stds.append(n_df["MAE"].std())
        else:
            mae_means.append(np.nan)
            mae_stds.append(0)

    colors = ['#E0E0E0' if n != 'band_l1' else '#2196F3' for n in present_norms]
    bars = ax.bar(range(len(present_norms)), mae_means, yerr=mae_stds,
                  color=colors, edgecolor='white', capsize=5)
    ax.set_xticks(range(len(present_norms)))
    ax.set_xticklabels([n.replace('_', '\n') for n in present_norms],
                       fontsize=10, rotation=0)
    ax.set_ylabel('MAE')
    ax.set_title('Normalization Ablation Study (K=4, M=20, α=1.0)',
                 fontweight='bold')

    for i, (m, s) in enumerate(zip(mae_means, mae_stds)):
        if not np.isnan(m):
            ax.text(i, m + s + 0.002, f'{m:.3f}', ha='center', fontsize=9)

    plt.tight_layout()
    out = os.path.join(plot_dir, 'ablation_normalization.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [saved] {out}")

    # Mode comparison
    mode_df = df[df["condition"] == "mode_comparison"]
    if len(mode_df) > 0:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        for idx, (metric, ylabel) in enumerate([
            ("MAE", "MAE"), ("elapsed_seconds", "Time (s)"),
            ("peak_memory_MB", "Peak Memory (MB)")
        ]):
            ax = axes[idx]
            for mode in ["single", "multiband"]:
                m_df = mode_df[mode_df["method"] == mode]
                if metric in m_df.columns and len(m_df) > 0:
                    vals = m_df[metric].dropna()
                    ax.bar(mode, vals.mean(), yerr=vals.std(),
                           color='#2196F3' if mode == 'single' else '#FF9800',
                           capsize=5, alpha=0.8)
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel)

        fig.suptitle('Single vs Multiband Mode Comparison',
                     fontweight='bold', y=1.02)
        plt.tight_layout()
        out = os.path.join(plot_dir, 'mode_comparison.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [saved] {out}")


def plot_split_half(splitcell_dir, plot_dir):
    """Plot split-half validation results."""
    for dataset in ["gage_seq", "droplet_merged"]:
        csv_path = os.path.join(splitcell_dir, dataset, "split_half_results.csv")
        if not os.path.exists(csv_path):
            continue

        df = pd.read_csv(csv_path)
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        metrics = [
            ("contact_r", "Contact Pearson r"),
            ("insulation_r", "Insulation Pearson r"),
            ("tad_f1", "TAD F1"),
            ("mean_map_r", "Mean Map r (baseline)"),
        ]

        for idx, (metric, ylabel) in enumerate(metrics):
            ax = axes[idx]
            vals = df[metric].dropna()
            if len(vals) > 0:
                ax.hist(vals, bins=20, alpha=0.7, color='#2196F3',
                        edgecolor='white')
                ax.axvline(vals.median(), color='#E53935', ls='--', lw=2,
                           label=f'Median: {vals.median():.3f}')
                ax.set_xlabel(ylabel)
                ax.set_ylabel('Count')
                ax.legend(fontsize=9)

        fig.suptitle(f'Split-half Validation: {dataset}',
                     fontweight='bold', y=1.02)
        plt.tight_layout()
        out = os.path.join(plot_dir, f'split_half_{dataset}.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [saved] {out}")


def plot_thunder_unified(thunder_dir, plot_dir):
    """Plot THUNDER unified comparison."""
    csv_path = os.path.join(thunder_dir, "summary.csv")
    if not os.path.exists(csv_path):
        print("  No THUNDER unified results found")
        return

    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, (metric, ylabel) in enumerate([("MAE", "MAE"), ("mean_r", "Mean Pearson r")]):
        ax = axes[idx]
        evals = ["A", "B", "C"]
        eval_labels = ["A: Native", "B: Common norm", "C: Common NNLS"]
        x = np.arange(len(evals))
        width = 0.25

        for m_idx, method in enumerate(["RIPHAMMER", "StdNMF", "THUNDER"]):
            vals = []
            for ev in evals:
                row = df[(df["evaluation"] == ev) & (df["method"] == method)]
                vals.append(row[metric].values[0] if len(row) > 0 else np.nan)
            color = METHOD_COLORS.get(method, '#000')
            ax.bar(x + m_idx * width, vals, width, label=method,
                   color=color, alpha=0.85, edgecolor='white')
            for i, v in enumerate(vals):
                if not np.isnan(v):
                    ax.text(x[i] + m_idx * width, v + 0.002,
                            f'{v:.3f}', ha='center', fontsize=8, rotation=45)

        ax.set_xticks(x + width)
        ax.set_xticklabels(eval_labels)
        ax.set_ylabel(ylabel)
        ax.legend()

    fig.suptitle('Unified Method Comparison: 3 Evaluation Modes',
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    out = os.path.join(plot_dir, 'thunder_unified.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [saved] {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="output/additional_experiments")
    args = parser.parse_args()

    plot_dir = os.path.join(args.outdir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    print("=== Plotting additional experiment results ===\n")

    print("1. Permutation tests")
    plot_permutation_tests(
        os.path.join(args.outdir, "phase2_hungarian"), plot_dir)

    print("\n2. Reference-free comparison")
    plot_reffree_comparison(
        os.path.join(args.outdir, "phase3_reffree"), plot_dir)

    print("\n3. Ablation study")
    plot_ablation(
        os.path.join(args.outdir, "phase3_reffree"), plot_dir)

    print("\n4. Split-half validation")
    plot_split_half(
        os.path.join(args.outdir, "phase5_splitcell"), plot_dir)

    print("\n5. THUNDER unified comparison")
    plot_thunder_unified(
        os.path.join(args.outdir, "thunder_unified"), plot_dir)

    print(f"\nAll plots saved to {plot_dir}/")


if __name__ == "__main__":
    main()
