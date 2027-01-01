#!/usr/bin/env python3
"""Plot consensus H n_init sweep results."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    csv_path = "results/round5/consensus_h/consensus_h_results.csv"
    df = pd.read_csv(csv_path)

    top_methods = ['C1_best_of_n', 'C3_common_kl', 'C4_median',
                   'C5_mean', 'C6_trimmed_mean']
    df_top = df[df['method'].isin(top_methods)].copy()

    seeds = sorted(df_top['seed'].unique())
    n_seeds = len(seeds)

    fig, axes = plt.subplots(1, n_seeds, figsize=(6*n_seeds, 5), sharey=True)
    if n_seeds == 1:
        axes = [axes]

    colors = {
        'C1_best_of_n': '#d62728',
        'C3_common_kl': '#2ca02c',
        'C4_median': '#1f77b4',
        'C5_mean': '#ff7f0e',
        'C6_trimmed_mean': '#9467bd',
    }
    labels = {
        'C1_best_of_n': 'Best-of-N',
        'C3_common_kl': 'Common KL Best',
        'C4_median': 'Median',
        'C5_mean': 'Mean',
        'C6_trimmed_mean': 'Trimmed Mean',
    }

    for ax, seed in zip(axes, seeds):
        ds = df_top[df_top['seed'] == seed]
        for method in top_methods:
            dm = ds[ds['method'] == method].sort_values('n_init')
            if len(dm) == 0:
                continue
            ax.plot(dm['n_init'], dm['MAE'], 'o-',
                    color=colors[method], label=labels[method], linewidth=2, markersize=6)

        ax.axhline(y=0.031, color='gray', linestyle='--', alpha=0.7, label='THUNDER R nrun=5')
        ax.set_xlabel('Number of initializations (n_init)', fontsize=12)
        ax.set_title(f'Seed {seed}', fontsize=14)
        ax.set_xscale('log')
        ax.set_xticks([1, 3, 5, 10])
        ax.set_xticklabels(['1', '3', '5', '10'])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc='upper right')

    axes[0].set_ylabel('MAE', fontsize=12)
    fig.suptitle('Consensus H: n_init sweep (validation seeds)', fontsize=15, fontweight='bold')
    plt.tight_layout()

    outpath = "plot/round5/consensus_h_ninit_sweep.png"
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {outpath}")

if __name__ == '__main__':
    main()
