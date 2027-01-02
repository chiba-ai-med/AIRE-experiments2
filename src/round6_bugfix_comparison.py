#!/usr/bin/env python3
"""Round 6 Section 8: Compare bugfix impact on RIPHAMMER accuracy.

Three comparisons:
  1. FS bandwidth mismatch: old (bw=1 always) vs fixed (bw=NMF bw)
  2. Stage 1 iteration cap: 200 vs 500
  3. Combined: both fixes applied

Uses dev seeds (5000-9000) with C3 consensus (10 restarts).

Usage:
  python -I src/round6_bugfix_comparison.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/bugfix_comparison
"""
import argparse
import gc
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF

PURE_TYPES = ["CD4_SP_thymocyte", "DN_thymocyte",
              "DP_thymocyte", "Mature_Treg_GFP"]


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
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in PURE_TYPES]
    return X_bulk[:, pure_idx], distances


def match_H_to_ref(H_list, ref_idx):
    ref_H = H_list[ref_idx]
    matched = []
    for i, H in enumerate(H_list):
        if i == ref_idx:
            matched.append(H.copy())
        else:
            perm, _ = hungarian_match_corr(H.T, ref_H.T)
            inv_perm = np.argsort(perm)
            matched.append(H[inv_perm].copy())
    return matched


def consensus_trimmed(all_H, all_loss, trim_frac=0.1):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    n = stacked.shape[0]
    trim_n = max(1, int(n * trim_frac))
    sorted_stack = np.sort(stacked, axis=0)
    trimmed = sorted_stack[trim_n:n - trim_n]
    if trimmed.shape[0] == 0:
        trimmed = sorted_stack
    return np.maximum(np.mean(trimmed, axis=0), 0)


def evaluate(H, true_fracs, method_name, elapsed, seed):
    H_norm = normalize_H_colsum1(H)
    perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
    m = compute_full_metrics(H_norm.T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }


CONFIGS = {
    "baseline_bw5_s1cap200": dict(
        bandwidth=5, stage1_max_iter=200, fs_bandwidth=1,
        label="Baseline (bw=5, s1=200, FS=bw1 bug)",
    ),
    "fix_fs_bw": dict(
        bandwidth=5, stage1_max_iter=200, fs_bandwidth=None,
        label="Fix FS bandwidth (bw=5, s1=200, FS=bw5)",
    ),
    "fix_s1_cap": dict(
        bandwidth=5, stage1_max_iter=500, fs_bandwidth=1,
        label="Fix S1 cap (bw=5, s1=500, FS=bw1 bug)",
    ),
    "fix_both": dict(
        bandwidth=5, stage1_max_iter=500, fs_bandwidth=None,
        label="Both fixes (bw=5, s1=500, FS=bw5)",
    ),
}


def run_config(X_mix, distances, seed, K, n_runs, config_name, cfg):
    all_H, all_loss = [], []

    for r in range(n_runs):
        fs_bw = cfg["fs_bandwidth"]
        model = TwoStageNMF(
            n_components=K, stage1_beta=2.0, stage2_beta=1.0,
            max_iter=500, stage1_max_iter=cfg["stage1_max_iter"],
            random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=0.15, bandwidth=cfg["bandwidth"],
            fs_bandwidth=fs_bw,
        )
        model.fit(X_mix, distances)
        all_H.append(model.H_.copy())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)

    return consensus_trimmed(all_H, all_loss), all_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-runs", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "bugfix_comparison.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        for cname, cfg in CONFIGS.items():
            print(f"  {cfg['label']}...", flush=True)
            t0 = time.time()
            H_c, losses = run_config(X_mix, distances, seed, K, args.n_runs,
                                     cname, cfg)
            elapsed = time.time() - t0
            r = evaluate(H_c, true_fracs, cname, elapsed, seed)
            all_results.append(r)
            print(f"    MAE={r['MAE']:.5f} r={r['mean_pearson_r']:.5f} "
                  f"({elapsed:.1f}s)", flush=True)

        pd.DataFrame(all_results).to_csv(outfile, index=False)
        gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}\n=== Summary ===", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
