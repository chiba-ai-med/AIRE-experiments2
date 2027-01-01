#!/usr/bin/env python3
"""Round 5 Section 7: Chromosome Consensus & Feature Bootstrap.

Methods:
  - ChrCons: per-chromosome independent NMF → consensus H across chromosomes
  - ChrCons_weighted: same, weighted by chromosome feature count
  - FeatureBootstrap: random 50% feature subsampling × n_boot times → consensus H
  - Standard_C3: standard full-genome multiband C3 (reference)

Usage:
  python -I src/round5_chr_consensus.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/chr_consensus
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
    return X_bulk[:, pure_idx], distances, features["chr"].values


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


def run_standard_c3(X_mix, distances, seed, n_runs, K=4):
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


def run_chr_consensus(X_mix, distances, chroms, seed, n_runs, K=4,
                      weighted=False):
    """Per-chromosome NMF with C3 consensus within each chr, then average across chrs."""
    unique_chrs = sorted(set(chroms))
    chr_H_list = []
    chr_sizes = []

    for chrom in unique_chrs:
        mask = chroms == chrom
        X_chr = X_mix[mask]
        d_chr = distances[mask]
        n_feat = X_chr.shape[0]

        if n_feat < K:
            continue

        all_H_chr, all_loss_chr = [], []
        for r in range(n_runs):
            model = TwoStageNMF(
                n_components=K, stage1_beta=2.0, stage2_beta=1.0,
                max_iter=500, random_state=seed + r * 7,
                normalize_h=True, normalize_bands=True,
                fs_method="entropy", fs_scope="per_band",
                fs_fraction=0.15, bandwidth=5,
            )
            model.fit(X_chr, d_chr)
            all_H_chr.append(model.H_.copy())
            loss = model.errors_[-1][1] if model.errors_ else np.inf
            all_loss_chr.append(loss)

        H_chr = consensus_H_trimmed(all_H_chr, all_loss_chr)
        chr_H_list.append(H_chr)
        chr_sizes.append(n_feat)

    if not chr_H_list:
        return np.ones((K, X_mix.shape[1])) / K

    # Match all chromosome H to chr1 (largest) as reference
    ref_H = chr_H_list[0]
    matched_chr_H = [chr_H_list[0]]
    for H in chr_H_list[1:]:
        perm, _ = hungarian_match_corr(H.T, ref_H.T)
        inv_perm = np.argsort(perm)
        matched_chr_H.append(H[inv_perm].copy())

    stacked = np.stack(matched_chr_H, axis=0)
    if weighted:
        weights = np.array(chr_sizes, dtype=float)
        weights /= weights.sum()
        H_avg = np.sum(stacked * weights[:, None, None], axis=0)
    else:
        H_avg = np.mean(stacked, axis=0)

    return np.maximum(H_avg, 0)


def run_feature_bootstrap(X_mix, distances, seed, n_boot, K=4,
                          subsample_frac=0.5):
    """Random feature subsampling with consensus H."""
    rng = np.random.RandomState(seed + 999)
    n_features = X_mix.shape[0]
    n_sub = int(n_features * subsample_frac)

    all_H, all_loss = [], []
    for b in range(n_boot):
        idx = rng.choice(n_features, size=n_sub, replace=False)
        X_sub = X_mix[idx]
        d_sub = distances[idx]

        model = TwoStageNMF(
            n_components=K, stage1_beta=2.0, stage2_beta=1.0,
            max_iter=500, random_state=seed + b * 7,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=0.15, bandwidth=5,
        )
        model.fit(X_sub, d_sub)
        all_H.append(model.H_.copy())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)

    return consensus_H_trimmed(all_H, all_loss)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances, chroms = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}, "
          f"{len(set(chroms))} chromosomes", flush=True)

    logfile = os.path.join(args.outdir, "chr_consensus_log.txt")
    all_results = []
    outfile = os.path.join(args.outdir, "chr_consensus.csv")

    for seed in args.seeds:
        msg = f"\n{'='*60}\nSeed {seed}"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # Standard C3
        t0 = time.time()
        H_std = run_standard_c3(X_mix, distances, seed, args.n_runs, K)
        elapsed = time.time() - t0
        r = evaluate(H_std, true_fracs, "Standard_C3", elapsed, seed)
        all_results.append(r)
        msg = f"  Standard C3       : MAE={r['MAE']:.5f} ({elapsed:.1f}s)"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        # Chromosome consensus (unweighted)
        t0 = time.time()
        H_cc = run_chr_consensus(X_mix, distances, chroms, seed, args.n_runs,
                                 K, weighted=False)
        elapsed = time.time() - t0
        r = evaluate(H_cc, true_fracs, "ChrCons_uniform", elapsed, seed)
        all_results.append(r)
        msg = f"  ChrCons uniform   : MAE={r['MAE']:.5f} ({elapsed:.1f}s)"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        # Chromosome consensus (weighted)
        t0 = time.time()
        H_ccw = run_chr_consensus(X_mix, distances, chroms, seed, args.n_runs,
                                  K, weighted=True)
        elapsed = time.time() - t0
        r = evaluate(H_ccw, true_fracs, "ChrCons_weighted", elapsed, seed)
        all_results.append(r)
        msg = f"  ChrCons weighted  : MAE={r['MAE']:.5f} ({elapsed:.1f}s)"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        # Feature bootstrap
        t0 = time.time()
        H_fb = run_feature_bootstrap(X_mix, distances, seed, args.n_boot, K)
        elapsed = time.time() - t0
        r = evaluate(H_fb, true_fracs, "FeatureBootstrap", elapsed, seed)
        all_results.append(r)
        msg = f"  FeatureBootstrap  : MAE={r['MAE']:.5f} ({elapsed:.1f}s)"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        pd.DataFrame(all_results).to_csv(outfile, index=False)
        gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}", flush=True)
    print("=== Summary ===", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
