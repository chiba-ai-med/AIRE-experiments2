#!/usr/bin/env python3
"""Round 6: Filtered consensus — select top-K restarts by loss before consensus.

Tests different filtering strategies to prevent consensus degradation
when n_runs is increased.

Usage:
  python -I src/round6_filtered_consensus.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/filtered_consensus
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


def consensus_median(all_H, all_loss):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    return np.maximum(np.median(stacked, axis=0), 0)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--total-runs", type=int, default=50)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)
    print(f"Total runs: {args.total_runs}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "filtered_consensus.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # Run all restarts
        t0 = time.time()
        all_H, all_loss = [], []
        for r in range(args.total_runs):
            model = TwoStageNMF(
                n_components=K, stage1_beta=2.0, stage2_beta=1.0,
                max_iter=500, random_state=seed + r * 7,
                normalize_h=True, normalize_bands=True,
                fs_method="entropy", fs_scope="per_band",
                fs_fraction=0.15, bandwidth=5,
            )
            model.fit(X_mix, distances)
            all_H.append(model.H_.copy())
            loss = model.errors_[-1][1] if model.errors_ else np.inf
            all_loss.append(loss)
        total_elapsed = time.time() - t0
        print(f"  All {args.total_runs} runs done ({total_elapsed:.1f}s)", flush=True)

        losses = np.array(all_loss)
        sorted_idx = np.argsort(losses)

        # 1. Best-of-N (THUNDER style)
        H_best = all_H[sorted_idx[0]]
        r = evaluate(H_best, true_fracs, "best_of_N", total_elapsed, seed)
        all_results.append(r)
        print(f"  best_of_N          : MAE={r['MAE']:.5f}", flush=True)

        # 2. Full consensus C3 and C4
        H_c3 = consensus_trimmed(all_H, all_loss)
        H_c4 = consensus_median(all_H, all_loss)
        r = evaluate(H_c3, true_fracs, "full_C3", total_elapsed, seed)
        all_results.append(r)
        print(f"  full_C3            : MAE={r['MAE']:.5f}", flush=True)
        r = evaluate(H_c4, true_fracs, "full_C4", total_elapsed, seed)
        all_results.append(r)
        print(f"  full_C4            : MAE={r['MAE']:.5f}", flush=True)

        # 3. Filtered consensus: top K% by loss
        for top_frac in [0.20, 0.30, 0.50, 0.70]:
            n_keep = max(3, int(args.total_runs * top_frac))
            top_idx = sorted_idx[:n_keep]
            sub_H = [all_H[i] for i in top_idx]
            sub_loss = [all_loss[i] for i in top_idx]

            H_fc3 = consensus_trimmed(sub_H, sub_loss)
            H_fc4 = consensus_median(sub_H, sub_loss)

            name_c3 = f"top{int(top_frac*100):02d}_C3"
            name_c4 = f"top{int(top_frac*100):02d}_C4"
            r = evaluate(H_fc3, true_fracs, name_c3, total_elapsed, seed)
            all_results.append(r)
            print(f"  {name_c3:20s}: MAE={r['MAE']:.5f} (n_keep={n_keep})", flush=True)
            r = evaluate(H_fc4, true_fracs, name_c4, total_elapsed, seed)
            all_results.append(r)
            print(f"  {name_c4:20s}: MAE={r['MAE']:.5f}", flush=True)

        # 4. Best subset consensus: use first N restarts only
        for n_use in [5, 10, 15, 20]:
            sub_H = all_H[:n_use]
            sub_loss = all_loss[:n_use]
            H_sc3 = consensus_trimmed(sub_H, sub_loss)
            name = f"first{n_use}_C3"
            r = evaluate(H_sc3, true_fracs, name, total_elapsed, seed)
            all_results.append(r)
            print(f"  {name:20s}: MAE={r['MAE']:.5f}", flush=True)

        pd.DataFrame(all_results).to_csv(outfile, index=False)
        del all_H, all_loss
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
