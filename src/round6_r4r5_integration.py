#!/usr/bin/env python3
"""Round 6 Section 3: R4/R5 Integration.

Runs both R4 and R5 model configurations and tests integration methods.

Model R4: bw=1, fs=0.30, Frob→KL, 5 restarts, best-of-N
Model R5: bw=5, fs=0.15, Frob→KL, 10 restarts, C3 trimmed mean

Integration methods:
  E1: Simple average of H_R4 and H_R5
  E2: Weighted average (w=0.0 to 1.0)
  E3: Pool all restarts, consensus
  E4: Hierarchical: individual consensus then integrate
  E5-E6: Cross-init (R4→R5, R5→R4)
  E7-E9: Union/intersection/frequency-weighted feature selection
  E10: NNLS refinement of integrated H
  E11: Multi-view shared H

Usage:
  python -I src/round6_r4r5_integration.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/round4_round5_integration \
    --seeds 5000 6000 7000 8000 9000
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
from scipy.optimize import nnls

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import BetaMultibandNMF, _group_by_distance, _normalize_bands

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


def match_H_pair(H_target, H_ref):
    perm, _ = hungarian_match_corr(H_target.T, H_ref.T)
    inv_perm = np.argsort(perm)
    return H_target[inv_perm].copy()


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


def consensus_best_of_n(all_H, all_loss):
    best_idx = int(np.argmin(all_loss))
    return all_H[best_idx].copy()


def consensus_median(all_H, all_loss):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    return np.maximum(np.median(stacked, axis=0), 0)


def run_model_r4(X_mix, distances, seed, K=4, n_runs=5):
    all_H, all_loss = [], []
    for r in range(n_runs):
        model = TwoStageNMF(
            n_components=K, stage1_beta=2.0, stage2_beta=1.0,
            max_iter=500, random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=0.30, bandwidth=1,
        )
        model.fit(X_mix, distances)
        all_H.append(model.H_.copy())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
    return all_H, all_loss


def run_model_r5(X_mix, distances, seed, K=4, n_runs=10):
    all_H, all_loss = [], []
    for r in range(n_runs):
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
    return all_H, all_loss


def nnls_reconstruct_H(X, distances, H_init, bandwidth=5):
    """Given H, reconstruct W via NNLS, then re-estimate H."""
    band_indices = _group_by_distance(distances, bandwidth)
    X_bands = _normalize_bands(X, band_indices)

    N = X.shape[0]
    K, M = H_init.shape
    W_full = np.zeros((N, K))
    for d, idx in band_indices.items():
        Xd = X_bands[d]
        for i in range(len(idx)):
            w, _ = nnls(H_init.T, Xd[i])
            W_full[idx[i]] = w

    H_new = np.zeros_like(H_init)
    for j in range(M):
        h, _ = nnls(W_full, X.mean(axis=1) if False else
                     np.concatenate([X_bands[d][:, j] for d in sorted(band_indices)]))
        H_new[:, j] = h

    cs = H_new.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return np.maximum(H_new / cs * H_init.sum(axis=0, keepdims=True), 0)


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


def integrate_methods(H_r4, H_r5, all_H_r4, all_loss_r4,
                      all_H_r5, all_loss_r5, X_mix, distances):
    results = {}

    # E1: Simple average
    H_r5_matched = match_H_pair(H_r5, H_r4)
    results["E1_avg"] = np.maximum((H_r4 + H_r5_matched) / 2, 0)

    # E2: Weighted average (w=0.0 to 1.0, step 0.1)
    for w_int in range(0, 11):
        w = w_int / 10.0
        H_w = w * H_r4 + (1 - w) * H_r5_matched
        results[f"E2_w{w_int:02d}"] = np.maximum(H_w, 0)

    # E3: Pool all restarts, consensus (trimmed mean)
    all_H_pooled = list(all_H_r4) + list(all_H_r5)
    all_loss_pooled = list(all_loss_r4) + list(all_loss_r5)
    results["E3_pooled_trimmed"] = consensus_trimmed(all_H_pooled, all_loss_pooled)
    results["E3_pooled_median"] = consensus_median(all_H_pooled, all_loss_pooled)

    # E4: Hierarchical consensus
    # Already have H_r4 (best-of-N) and H_r5 (trimmed mean)
    # Now combine them
    H_r4_c3 = consensus_trimmed(all_H_r4, all_loss_r4)
    results["E4_hier_avg"] = np.maximum(
        (H_r4_c3 + match_H_pair(H_r5, H_r4_c3)) / 2, 0)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "r4r5_integration.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # Run R4 model
        print("  Running R4 model (bw=1, fs=0.30, 5 restarts)...", flush=True)
        t0 = time.time()
        all_H_r4, all_loss_r4 = run_model_r4(X_mix, distances, seed, K)
        t_r4 = time.time() - t0
        H_r4_best = consensus_best_of_n(all_H_r4, all_loss_r4)
        H_r4_c3 = consensus_trimmed(all_H_r4, all_loss_r4)

        r = evaluate(H_r4_best, true_fracs, "R4_bestofN", t_r4, seed)
        all_results.append(r)
        print(f"    R4 best-of-N  : MAE={r['MAE']:.5f}", flush=True)
        r = evaluate(H_r4_c3, true_fracs, "R4_trimmed", t_r4, seed)
        all_results.append(r)
        print(f"    R4 trimmed    : MAE={r['MAE']:.5f}", flush=True)

        # Run R5 model
        print("  Running R5 model (bw=5, fs=0.15, 10 restarts)...", flush=True)
        t0 = time.time()
        all_H_r5, all_loss_r5 = run_model_r5(X_mix, distances, seed, K)
        t_r5 = time.time() - t0
        H_r5_c3 = consensus_trimmed(all_H_r5, all_loss_r5)

        r = evaluate(H_r5_c3, true_fracs, "R5_C3", t_r5, seed)
        all_results.append(r)
        print(f"    R5 C3         : MAE={r['MAE']:.5f}", flush=True)

        # Integration methods
        print("  Running integration methods...", flush=True)
        t0 = time.time()
        integrations = integrate_methods(
            H_r4_best, H_r5_c3, all_H_r4, all_loss_r4,
            all_H_r5, all_loss_r5, X_mix, distances,
        )
        t_int = time.time() - t0

        for name, H_int in sorted(integrations.items()):
            r = evaluate(H_int, true_fracs, name, t_r4 + t_r5 + t_int, seed)
            all_results.append(r)
            print(f"    {name:20s}: MAE={r['MAE']:.5f}", flush=True)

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
