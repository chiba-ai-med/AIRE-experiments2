#!/usr/bin/env python3
"""Round 4 Phase 9: Ablation study of S4_bw5_ent+KL_15pct.

Tests the contribution of each component:
  1. Full model: bandwidth=5, entropy FS 15%, Frob→KL two-stage
  2. No bandwidth merging (bandwidth=1)
  3. No feature selection (100%)
  4. No two-stage (single-stage KL)
  5. Stage1=KL (instead of Frob)
  6. Stage2=Frob (instead of KL)
  7. Feature fraction variants (5%, 30%, 50%)
  8. Bandwidth variants (2, 3, 10)

Usage:
  python -I src/round4_ablation.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round4/ablation
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF as skNMF

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import BetaMultibandNMF


def load_simulation(sim_dir):
    X_bulk = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(sim_dir, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"],
    )
    cells = pd.read_csv(
        os.path.join(sim_dir, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"],
    )
    distances = (features["bin_j"] - features["bin_i"]).values
    pure_types = [
        "CD4_SP_thymocyte", "DN_thymocyte",
        "DP_thymocyte", "Mature_Treg_GFP",
    ]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances


def evaluate(H_est, true_fracs, method_name, elapsed, seed):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed,
        "MAE": m["MAE"], "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }


ABLATION_CONFIGS = [
    ("Full_bw5_FS15_FrobKL",
     dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0, bandwidth=5)),
    ("No_bandwidth(bw=1)",
     dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0, bandwidth=1)),
    ("No_FS(100%)",
     dict(fs_fraction=1.0, stage1_beta=2.0, stage2_beta=1.0, bandwidth=5)),
    ("Single_stage_KL",
     dict(fs_fraction=1.0, stage1_beta=1.0, stage2_beta=1.0, bandwidth=5)),
    ("S1=KL_S2=KL",
     dict(fs_fraction=0.15, stage1_beta=1.0, stage2_beta=1.0, bandwidth=5)),
    ("S1=Frob_S2=Frob",
     dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=2.0, bandwidth=5)),
    ("FS_5pct",
     dict(fs_fraction=0.05, stage1_beta=2.0, stage2_beta=1.0, bandwidth=5)),
    ("FS_30pct",
     dict(fs_fraction=0.30, stage1_beta=2.0, stage2_beta=1.0, bandwidth=5)),
    ("FS_50pct",
     dict(fs_fraction=0.50, stage1_beta=2.0, stage2_beta=1.0, bandwidth=5)),
    ("bw=2",
     dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0, bandwidth=2)),
    ("bw=3",
     dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0, bandwidth=3)),
    ("bw=10",
     dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0, bandwidth=10)),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    MI = args.max_iter
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "ablation.csv")

    for seed in args.seeds:
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)
        print(f"\nSeed {seed}", flush=True)

        for name, cfg in ABLATION_CONFIGS:
            t0 = time.time()
            try:
                ts = TwoStageNMF(
                    n_components=K, max_iter=MI, random_state=seed,
                    fs_method="entropy", fs_scope="per_band", **cfg,
                )
                ts.fit(X_mix, distances)
                elapsed = time.time() - t0
                r = evaluate(ts.H_, true_fracs, name, elapsed, seed)
                all_results.append(r)
                print(f"  {name:30s}: MAE={r['MAE']:.5f} ({elapsed:.1f}s)", flush=True)
            except Exception as e:
                elapsed = time.time() - t0
                all_results.append({
                    "method": name, "seed": seed, "MAE": np.nan,
                    "mean_pearson_r": np.nan, "elapsed_seconds": elapsed,
                })
                print(f"  {name:30s}: FAILED ({e})", flush=True)
            del ts
            gc.collect()

        df = pd.DataFrame(all_results)
        df.to_csv(outfile, index=False)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\nSaved {len(df)} rows to {outfile}", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print("\nAblation summary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
