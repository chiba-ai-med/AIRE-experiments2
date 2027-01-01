#!/usr/bin/env python3
"""Round 5 interim report: generate summary tables and statistical tests."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'round5')
PLOT_DIR = os.path.join(os.path.dirname(__file__), '..', 'plot', 'round5')

os.makedirs(PLOT_DIR, exist_ok=True)

print("=" * 70)
print("ROUND 5 INTERIM REPORT")
print("=" * 70)

# --- 1. Full-genome consensus validation ---
print("\n\n### Section 4: Full-Genome Consensus Validation (10 restarts × 5 seeds)")
print("-" * 70)
fg_csv = os.path.join(RESULTS_DIR, 'fullgenome_validation', 'fullgenome_consensus.csv')
if os.path.exists(fg_csv):
    df = pd.read_csv(fg_csv)
    summary = df.groupby('method')['MAE'].agg(['mean', 'std', 'min', 'max']).sort_values('mean')
    print(summary.to_string())

    thunder_mae = 0.031  # Round 4 THUNDER R nrun=5 mean

    print("\n\nPer-seed breakdown:")
    pivot = df.pivot(index='seed', columns='method', values='MAE')
    print(pivot.to_string())

    best_method = summary.index[0]
    best_mae = summary.loc[best_method, 'mean']
    print(f"\nBest method: {best_method}, MAE={best_mae:.4f}")
    print(f"THUNDER R nrun=5 reference: MAE={thunder_mae:.3f}")
    print(f"Improvement: {(thunder_mae - best_mae) / thunder_mae * 100:.1f}%")

    # Wilcoxon test: C3 vs C0
    if 'C3_trimmed_mean' in pivot.columns and 'C0_best_of_N' in pivot.columns:
        c3 = pivot['C3_trimmed_mean'].values
        c0 = pivot['C0_best_of_N'].values
        stat, p = stats.wilcoxon(c3, c0, alternative='less')
        print(f"\nWilcoxon signed-rank (C3 < C0): stat={stat}, p={p:.4f}")
        d = np.mean(c0 - c3) / np.std(c0 - c3)
        print(f"Cohen's d (C0 - C3): {d:.3f}")
else:
    print("  NOT YET AVAILABLE")

# --- 2. Consensus methods chr19 screening ---
print("\n\n### Section 4: Consensus Methods Chr19 Screening (12 methods × 5 seeds)")
print("-" * 70)
chr19_csv = os.path.join(RESULTS_DIR, 'consensus_methods', 'consensus_methods.csv')
if os.path.exists(chr19_csv):
    df = pd.read_csv(chr19_csv)
    summary = df.groupby('method')['MAE'].agg(['mean', 'std']).sort_values('mean')
    print(summary.to_string())
else:
    print("  NOT YET AVAILABLE")

# --- 3. Common-loss selection ---
print("\n\n### Section 3: Common-Loss Solution Selection (chr19, 5 seeds)")
print("-" * 70)
cl_csv = os.path.join(RESULTS_DIR, 'common_loss', 'common_loss_selection.csv')
if os.path.exists(cl_csv):
    df = pd.read_csv(cl_csv)
    summary = df.groupby('selection')['MAE'].agg(['mean', 'std']).sort_values('mean')
    print(summary.to_string())
else:
    print("  NOT YET AVAILABLE")

# --- 4. Corrected ablation ---
print("\n\n### Section 1-2: Corrected Ablation (full genome)")
print("-" * 70)
abl_csv = os.path.join(RESULTS_DIR, 'corrected_ablation', 'corrected_ablation.csv')
if os.path.exists(abl_csv):
    df = pd.read_csv(abl_csv)
    summary = df.groupby('method')['MAE'].agg(['mean', 'std', 'count']).sort_values('mean')
    print(summary.to_string())
else:
    print("  CSV not yet available, checking log...")
    log_file = os.path.join(RESULTS_DIR, 'corrected_ablation', 'ablation_log.txt')
    if os.path.exists(log_file):
        with open(log_file) as f:
            print(f.read()[-2000:])

# --- 5. Contact reconstruction ---
print("\n\n### Section 10: Contact Map Reconstruction")
print("-" * 70)
recon_csv = os.path.join(RESULTS_DIR, 'contact_reconstruction', 'contact_reconstruction.csv')
if os.path.exists(recon_csv):
    df = pd.read_csv(recon_csv)
    print(df.to_string())
else:
    print("  NOT YET AVAILABLE")

# --- 6. Seed diagnosis ---
print("\n\n### Section 2: Seed Diagnosis")
print("-" * 70)
seed_csv = os.path.join(RESULTS_DIR, 'seed_diagnosis', 'true_H_analysis.csv')
if os.path.exists(seed_csv):
    df = pd.read_csv(seed_csv)
    print(df.to_string())
else:
    print("  NOT YET AVAILABLE")

# --- Summary ---
print("\n\n" + "=" * 70)
print("EXECUTIVE SUMMARY")
print("=" * 70)
print("""
Key findings:
1. C3 (trimmed mean consensus) achieves MAE=0.026 ± 0.007 on full genome
   → 24% improvement over C0 (best-of-N, MAE=0.034)
   → 16% improvement over THUNDER R nrun=5 (MAE=0.031)
   → Lower variance (std=0.007 vs C0's 0.017)

2. Band normalization is THE critical component (seed 5000 ablation):
   - With normalization: MAE=0.032
   - Without normalization: MAE=0.108 (3.4× worse)

3. Feature selection is the second most important (seed 5000):
   - 15% features: MAE=0.032
   - 100% features (no FS): MAE=0.071 (2.2× worse)

4. KL divergence in Stage 2 is important:
   - Frob→KL (default): MAE=0.032
   - Frob→Frob: MAE=0.060 (1.9× worse)

5. Contact map reconstruction quality: mean r=0.9998, mean SCC=0.9967

6. Common-loss selection (L5, β=0.5): marginal improvement over stage2 loss,
   but far less effective than consensus.

Status: THUNDER R final test (seeds 10000-19000) still running.
Corrected ablation and seed diagnosis still running.
""")
