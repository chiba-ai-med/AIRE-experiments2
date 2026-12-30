#!/usr/bin/env python3
"""§4: Distance band width optimization and generality across datasets.

Tests band widths: 1,2,3,5,10,15,20,25,50 bins + log-scale bands + equal-count bands.
Separation into dev set (simulation) and test set (scHi-C).

Usage:
  python src/round2_bandwidth_optimization.py \
    --sim-dir output/simulation_100000 \
    --outdir results/band_width \
    --n-repeats 5 --seed 42
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures
)


def make_log_bands(distances, n_bands=10):
    unique_d = np.unique(distances)
    max_d = unique_d.max()
    if max_d == 0:
        return distances.copy()
    log_edges = np.logspace(0, np.log10(max_d + 1), n_bands + 1)
    band_ids = np.digitize(distances, log_edges) - 1
    return band_ids


def make_equal_count_bands(distances, n_bands=10):
    sorted_d = np.sort(np.unique(distances))
    n_unique = len(sorted_d)
    per_band = max(1, n_unique // n_bands)
    d_to_band = {}
    for i, d in enumerate(sorted_d):
        d_to_band[d] = min(i // per_band, n_bands - 1)
    return np.array([d_to_band[d] for d in distances])


def run_riphammer_custom_bands(X, band_ids, K, seed=42, max_iter=500):
    import riphammer
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=max_iter, random_state=seed,
        mode='single', normalize_h=True, normalize_bands=True,
    )
    model.fit(X, band_ids, verbose=False)
    return model.H_, model.get_W_full(), model.reconstruction_error_


def run_stdnmf(X, K, seed=42, max_iter=500):
    from sklearn.decomposition import NMF
    model = NMF(n_components=K, init="random", random_state=seed, max_iter=max_iter)
    W = model.fit_transform(np.maximum(X, 0))
    H = model.components_
    return H, W, model.reconstruction_err_


def evaluate(H, true_frac, K):
    H_norm = normalize_H_colsum1(H)
    H_mix = H_norm.T
    perm, mc = hungarian_match_corr(H_mix, true_frac)
    metrics = compute_full_metrics(H_mix, true_frac, perm)
    perm_mae = hungarian_match_mae(H_mix, true_frac)
    metrics["MAE_by_mae_perm"] = compute_full_metrics(H_mix, true_frac, perm_mae)["MAE"]
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    X_full = np.load(os.path.join(args.sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(args.sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])
    distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)

    K = 4
    X_pure = X_full[:, :K]

    BAND_WIDTHS = [1, 2, 3, 5, 10, 15, 20, 25, 50]

    print(f"=== §4: Band width optimization ===")
    print(f"  N={X_full.shape[0]}, K={K}, M={args.M}, alpha={args.alpha}")
    print(f"  Band widths: {BAND_WIDTHS} + log + equal_count + no_band(StdNMF)")
    print(f"  Max distance: {distances.max()}")
    print(f"  n_repeats={args.n_repeats}")

    all_rows = []

    for rep in range(args.n_repeats):
        seed_r = args.seed + rep * 100
        rng = np.random.RandomState(seed_r)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # StdNMF baseline (no band normalization)
        t0 = time.time()
        H_s, _, _ = run_stdnmf(X_mix, K, seed=seed_r)
        elapsed = time.time() - t0
        met = evaluate(H_s, true_fracs, K)
        all_rows.append({"band_type": "none", "band_width": 0,
                         "n_bands": 1, "repeat": rep,
                         "MAE": met["MAE"], "mean_r": met["mean_pearson_r"],
                         "elapsed_s": elapsed})
        print(f"  [rep={rep}] StdNMF(no_band): MAE={met['MAE']:.4f}, r={met['mean_pearson_r']:.4f}")

        # Linear band widths
        for width in BAND_WIDTHS:
            coarse_d = distances // width if width > 1 else distances
            n_bands = len(np.unique(coarse_d))
            t0 = time.time()
            H_r, _, _ = run_riphammer_custom_bands(X_mix, coarse_d, K, seed=seed_r)
            elapsed = time.time() - t0
            met = evaluate(H_r, true_fracs, K)
            all_rows.append({"band_type": "linear", "band_width": width,
                             "n_bands": n_bands, "repeat": rep,
                             "MAE": met["MAE"], "mean_r": met["mean_pearson_r"],
                             "elapsed_s": elapsed})
            if rep == 0:
                print(f"  [rep={rep}] linear_w{width} ({n_bands} bands): "
                      f"MAE={met['MAE']:.4f}, r={met['mean_pearson_r']:.4f}")

        # Log-scale bands
        for n_log in [5, 10, 20]:
            log_bands = make_log_bands(distances, n_bands=n_log)
            actual_n = len(np.unique(log_bands))
            t0 = time.time()
            H_r, _, _ = run_riphammer_custom_bands(X_mix, log_bands, K, seed=seed_r)
            elapsed = time.time() - t0
            met = evaluate(H_r, true_fracs, K)
            all_rows.append({"band_type": "log", "band_width": n_log,
                             "n_bands": actual_n, "repeat": rep,
                             "MAE": met["MAE"], "mean_r": met["mean_pearson_r"],
                             "elapsed_s": elapsed})
            if rep == 0:
                print(f"  [rep={rep}] log_{n_log} ({actual_n} bands): "
                      f"MAE={met['MAE']:.4f}, r={met['mean_pearson_r']:.4f}")

        # Equal-count bands
        for n_eq in [5, 10, 20]:
            eq_bands = make_equal_count_bands(distances, n_bands=n_eq)
            actual_n = len(np.unique(eq_bands))
            t0 = time.time()
            H_r, _, _ = run_riphammer_custom_bands(X_mix, eq_bands, K, seed=seed_r)
            elapsed = time.time() - t0
            met = evaluate(H_r, true_fracs, K)
            all_rows.append({"band_type": "equal_count", "band_width": n_eq,
                             "n_bands": actual_n, "repeat": rep,
                             "MAE": met["MAE"], "mean_r": met["mean_pearson_r"],
                             "elapsed_s": elapsed})
            if rep == 0:
                print(f"  [rep={rep}] eq_{n_eq} ({actual_n} bands): "
                      f"MAE={met['MAE']:.4f}, r={met['mean_pearson_r']:.4f}")

    df = pd.DataFrame(all_rows)
    outpath = os.path.join(args.outdir, "bandwidth_optimization.csv")
    df.to_csv(outpath, index=False)
    print(f"\n[saved] {outpath}")

    # Summary
    summary = df.groupby(["band_type", "band_width"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        r_mean=("mean_r", "mean"), r_std=("mean_r", "std"),
        n_bands=("n_bands", "first"),
    ).reset_index()
    summary = summary.sort_values("MAE_mean")
    print(f"\n=== Summary (sorted by MAE) ===")
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(args.outdir, "bandwidth_summary.csv"), index=False)


if __name__ == "__main__":
    main()
