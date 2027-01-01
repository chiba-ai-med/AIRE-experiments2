#!/usr/bin/env python3
"""Round 5 interim plots: consensus validation, ablation, common-loss."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'round5')
PLOT_DIR = os.path.join(os.path.dirname(__file__), '..', 'plot', 'round5')
os.makedirs(PLOT_DIR, exist_ok=True)

THUNDER_MAE = 0.031

# --- Plot 1: Full-genome consensus comparison ---
fg_csv = os.path.join(RESULTS_DIR, 'fullgenome_validation', 'fullgenome_consensus.csv')
if os.path.exists(fg_csv):
    df = pd.read_csv(fg_csv)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1a: Box plot
    ax = axes[0]
    methods = ['C0_best_of_N', 'C2_median_all', 'C3_trimmed_mean', 'C4_mean_top50']
    labels = ['C0\n(best-of-N)', 'C2\n(median)', 'C3\n(trimmed mean)', 'C4\n(mean top50%)']
    colors = ['#4292c6', '#74c476', '#e6550d', '#9e9ac8']

    data = [df[df['method'] == m]['MAE'].values for m in methods]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    ax.set_xticklabels(labels)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.axhline(y=THUNDER_MAE, color='red', linestyle='--', linewidth=1.5, label='THUNDER R nrun=5')
    ax.set_ylabel('MAE')
    ax.set_title('Full-Genome Consensus Validation\n(10 restarts × 5 seeds)')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 0.07)

    # 1b: Per-seed heatmap
    ax = axes[1]
    pivot = df.pivot(index='seed', columns='method', values='MAE')
    pivot = pivot[methods]
    pivot.columns = ['C0', 'C2', 'C3', 'C4']

    im = ax.imshow(pivot.values, cmap='RdYlGn_r', aspect='auto', vmin=0.01, vmax=0.06)
    ax.set_xticks(range(4))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(5))
    ax.set_yticklabels(pivot.index)
    ax.set_ylabel('Seed')
    ax.set_title('MAE by Seed × Method')

    for i in range(5):
        for j in range(4):
            val = pivot.values[i, j]
            color = 'white' if val > 0.04 else 'black'
            ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=9, color=color)

    plt.colorbar(im, ax=ax, label='MAE')

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, 'fullgenome_consensus_validation.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

# --- Plot 2: Chr19 consensus methods screening ---
chr19_csv = os.path.join(RESULTS_DIR, 'consensus_methods', 'consensus_methods.csv')
if os.path.exists(chr19_csv):
    df = pd.read_csv(chr19_csv)
    summary = df.groupby('method')['MAE'].agg(['mean', 'std']).sort_values('mean')

    fig, ax = plt.subplots(figsize=(12, 5))
    x = range(len(summary))
    bars = ax.bar(x, summary['mean'], yerr=summary['std'], capsize=4,
                  color='#4292c6', alpha=0.7, edgecolor='black', linewidth=0.5)

    ax.axhline(y=THUNDER_MAE, color='red', linestyle='--', linewidth=1.5, label='THUNDER R nrun=5')
    ax.set_xticks(x)
    ax.set_xticklabels(summary.index, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('MAE')
    ax.set_title('Consensus Methods Screening (chr19, 5 seeds)')
    ax.legend(loc='upper right')

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, 'chr19_consensus_screening.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

# --- Plot 3: Corrected ablation (from log, seed 5000) ---
ablation_log = os.path.join(RESULTS_DIR, 'corrected_ablation', 'ablation_log.txt')
if os.path.exists(ablation_log):
    with open(ablation_log) as f:
        lines = f.readlines()

    seed5000_configs = []
    in_seed5000 = False
    for line in lines:
        line = line.strip()
        if 'Seed 5000' in line:
            in_seed5000 = True
            continue
        if 'Seed 6000' in line:
            in_seed5000 = False
            break
        if in_seed5000 and ': MAE=' in line:
            parts = line.split(': MAE=')
            name = parts[0].strip()
            mae = float(parts[1].split(' ')[0])
            seed5000_configs.append((name, mae))

    if seed5000_configs:
        seed5000_configs.sort(key=lambda x: x[1])
        names, maes = zip(*seed5000_configs)

        fig, ax = plt.subplots(figsize=(12, 6))
        colors_map = []
        for n in names:
            if 'norm=False' in n or 'flat' in n:
                colors_map.append('#d73027')
            elif 'SingleStage' in n:
                colors_map.append('#fc8d59')
            elif 'No_FS' in n or 'FS_50' in n or 'FS_30' in n:
                colors_map.append('#fee090')
            elif n == 'Full_bw5_FS15_FrobKL':
                colors_map.append('#1a9850')
            else:
                colors_map.append('#91bfdb')

        bars = ax.barh(range(len(names)), maes, color=colors_map, edgecolor='black', linewidth=0.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel('MAE')
        ax.set_title('Corrected Ablation (Seed 5000, Full Genome)')
        ax.axvline(x=THUNDER_MAE, color='red', linestyle='--', linewidth=1.5, label='THUNDER R nrun=5')
        ax.legend(loc='lower right')
        ax.invert_yaxis()

        plt.tight_layout()
        out_path = os.path.join(PLOT_DIR, 'corrected_ablation_seed5000.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {out_path}")

# --- Plot 4: Common-loss selection ---
cl_csv = os.path.join(RESULTS_DIR, 'common_loss', 'common_loss_selection.csv')
if os.path.exists(cl_csv):
    df = pd.read_csv(cl_csv)
    summary = df.groupby('selection')['MAE'].agg(['mean', 'std']).sort_values('mean')

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(summary))
    colors_cl = ['#1a9850' if 'Oracle' in idx else '#4292c6' for idx in summary.index]
    bars = ax.bar(x, summary['mean'], yerr=summary['std'], capsize=4,
                  color=colors_cl, alpha=0.7, edgecolor='black', linewidth=0.5)

    ax.axhline(y=THUNDER_MAE, color='red', linestyle='--', linewidth=1.5, label='THUNDER R nrun=5')
    ax.set_xticks(x)
    ax.set_xticklabels(summary.index, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('MAE')
    ax.set_title('Common-Loss Solution Selection (chr19, 5 seeds)')
    ax.legend(loc='upper right')

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, 'common_loss_selection.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

print("\nAll available plots generated.")
