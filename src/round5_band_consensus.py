#!/usr/bin/env python3
"""Round 5 Section 6: Distance-Band Consensus.

Each distance band is decomposed independently, then H matrices are
averaged across bands. This tests whether band-independent decomposition
with consensus outperforms the shared-H multiband approach.

Methods:
  - BandCons: per-band NMF (n_runs each), consensus H per band, average across bands
  - BandCons_weighted: same but weight by band size
  - Standard_C3: standard multiband consensus (reference)

Usage:
  python -I src/round5_band_consensus.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/band_consensus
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
from experimental.beta_nmf import BetaMultibandNMF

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


def consensus_H_trimmed(all_H, all_loss, trim_frac=0.1):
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


def run_standard_consensus(X_mix, distances, seed, n_runs, K=4):
    """Standard multiband consensus C3."""
    from experimental.hybrid_nmf import TwoStageNMF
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
    return consensus_H_trimmed(all_H, all_loss)


def run_band_consensus(X_mix, distances, seed, n_runs, K=4,
                       bandwidth=5, weighted=False):
    """Per-band independent NMF, consensus within each band, average across bands."""
    from experimental.beta_nmf import _group_by_distance

    band_indices = _group_by_distance(distances, bandwidth)

    band_H_list = []
    band_sizes = []

    for d_key in sorted(band_indices.keys()):
        idx = band_indices[d_key]
        X_band = X_mix[idx]
        n_band = X_band.shape[0]
        band_sizes.append(n_band)

        if n_band < K:
            continue

        # Column-sum normalize this band
        col_sums = X_band.sum(axis=0, keepdims=True)
        col_sums[col_sums == 0] = 1.0
        X_band_norm = X_band / col_sums

        all_H_band, all_loss_band = [], []
        for r in range(n_runs):
            rng = np.random.RandomState(seed + r * 7 + d_key * 100)
            W = rng.rand(n_band, K) + 1e-10
            H = rng.rand(K, X_mix.shape[1]) + 1e-10

            # Simple Frobenius NMF (no bands needed — single band)
            for it in range(300):
                WH = W @ H
                WH[WH == 0] = 1e-10
                H *= (W.T @ X_band_norm) / (W.T @ WH + 1e-10)
                h_norms = H.sum(axis=1, keepdims=True)
                h_norms[h_norms == 0] = 1.0
                H /= h_norms
                W *= h_norms.T
                WH = W @ H
                WH[WH == 0] = 1e-10
                W *= (X_band_norm @ H.T) / (WH @ H.T + 1e-10)

            loss = np.sum((X_band_norm - W @ H) ** 2)
            all_H_band.append(H.copy())
            all_loss_band.append(loss)

        # Consensus H for this band
        H_band = consensus_H_trimmed(all_H_band, all_loss_band)
        band_H_list.append(H_band)

    if not band_H_list:
        return np.ones((K, X_mix.shape[1])) / K

    # Average H across bands
    stacked = np.stack(band_H_list, axis=0)  # (n_bands, K, M)
    if weighted:
        weights = np.array(band_sizes[:len(band_H_list)], dtype=float)
        weights /= weights.sum()
        H_avg = np.sum(stacked * weights[:, None, None], axis=0)
    else:
        H_avg = np.mean(stacked, axis=0)

    return np.maximum(H_avg, 0)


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
    outfile = os.path.join(args.outdir, "band_consensus.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed}", flush=True)

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # Standard C3
        t0 = time.time()
        H_std = run_standard_consensus(X_mix, distances, seed, args.n_runs, K)
        elapsed = time.time() - t0
        r = evaluate(H_std, true_fracs, "Standard_C3", elapsed, seed)
        all_results.append(r)
        print(f"  Standard C3     : MAE={r['MAE']:.5f} ({elapsed:.1f}s)", flush=True)

        # Band consensus (unweighted)
        t0 = time.time()
        H_bc = run_band_consensus(X_mix, distances, seed, args.n_runs, K,
                                  weighted=False)
        elapsed = time.time() - t0
        r = evaluate(H_bc, true_fracs, "BandCons_uniform", elapsed, seed)
        all_results.append(r)
        print(f"  BandCons uniform: MAE={r['MAE']:.5f} ({elapsed:.1f}s)", flush=True)

        # Band consensus (weighted by band size)
        t0 = time.time()
        H_bcw = run_band_consensus(X_mix, distances, seed, args.n_runs, K,
                                   weighted=True)
        elapsed = time.time() - t0
        r = evaluate(H_bcw, true_fracs, "BandCons_weighted", elapsed, seed)
        all_results.append(r)
        print(f"  BandCons weight : MAE={r['MAE']:.5f} ({elapsed:.1f}s)", flush=True)

        pd.DataFrame(all_results).to_csv(outfile, index=False)
        gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}", flush=True)
    print("=== Summary ===", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
