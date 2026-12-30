#!/usr/bin/env python3
"""§5: Why band normalization works - mechanistic analysis.

1. Distance-stratified data characteristics
2. Objective function contribution by distance band
3. Distance-range-specific NMF (run on individual bands)
4. Leave-one-band-out analysis

Usage:
  python src/round2_band_mechanism.py \
    --sim-dir output/simulation_100000 \
    --outdir results/band_mechanism \
    --seed 42
"""
import argparse
import os
import sys
import time
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics,
    normalize_H_colsum1, generate_mixtures
)


def run_riphammer(X, distances, K, seed=42, max_iter=500):
    import riphammer
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=max_iter, random_state=seed,
        mode='single', normalize_h=True, normalize_bands=True,
    )
    model.fit(X, distances, verbose=False)
    return model.H_, model.get_W_full(), model.reconstruction_error_


def run_stdnmf(X, K, seed=42, max_iter=500):
    from sklearn.decomposition import NMF
    model = NMF(n_components=K, init="random", random_state=seed, max_iter=max_iter)
    W = model.fit_transform(np.maximum(X, 0))
    H = model.components_
    return H, W


def evaluate(H, true_frac):
    H_norm = normalize_H_colsum1(H)
    H_mix = H_norm.T
    perm, mc = hungarian_match_corr(H_mix, true_frac)
    metrics = compute_full_metrics(H_mix, true_frac, perm)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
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
    rng = np.random.RandomState(args.seed)
    X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

    unique_d = np.unique(distances)
    print(f"=== §5: Band normalization mechanism analysis ===")
    print(f"  N={X_full.shape[0]}, K={K}, unique distances: {len(unique_d)}")
    print(f"  Distance range: {unique_d.min()} to {unique_d.max()}")

    # --- Analysis 1: Distance-stratified data characteristics ---
    print("\n--- 1. Distance-stratified data characteristics ---")
    band_stats = []
    for d in unique_d:
        mask = distances == d
        X_band = X_mix[mask, :]
        n_feat = mask.sum()
        mean_val = np.mean(X_band)
        std_val = np.std(X_band)
        total_signal = np.sum(X_band)
        sparsity = np.mean(X_band == 0)
        cv = std_val / mean_val if mean_val > 0 else np.inf
        col_sums = X_band.sum(axis=0)
        col_sum_cv = np.std(col_sums) / np.mean(col_sums) if np.mean(col_sums) > 0 else 0

        # Per-band deconvolution quality (correlation of true vs observed)
        X_pure_band = X_pure[mask, :]
        per_ct_signal = X_pure_band.sum(axis=0)
        signal_ratio = per_ct_signal / per_ct_signal.sum() if per_ct_signal.sum() > 0 else per_ct_signal

        band_stats.append({
            "distance": int(d), "n_features": int(n_feat),
            "mean_value": float(mean_val), "std_value": float(std_val),
            "total_signal": float(total_signal), "sparsity": float(sparsity),
            "cv": float(cv), "col_sum_cv": float(col_sum_cv),
            "signal_frac": signal_ratio.tolist(),
        })
        if d <= 5 or d % 10 == 0:
            print(f"  d={d}: n={n_feat}, mean={mean_val:.4f}, sparsity={sparsity:.3f}, "
                  f"col_sum_CV={col_sum_cv:.3f}")

    pd.DataFrame(band_stats).to_csv(
        os.path.join(args.outdir, "distance_band_characteristics.csv"), index=False)

    # --- Analysis 2: Objective function contribution by band ---
    print("\n--- 2. Objective function contribution by distance ---")
    H_raw, W_raw = run_stdnmf(X_mix, K, seed=args.seed)
    H_band, W_band, _ = run_riphammer(X_mix, distances, K, seed=args.seed)

    band_contributions = []
    for d in unique_d:
        mask = distances == d
        X_d = X_mix[mask, :]
        W_raw_d = W_raw[mask, :]
        W_band_d = W_band[mask, :]

        recon_raw = W_raw_d @ H_raw
        recon_band = W_band_d @ H_band

        frobenius_raw = float(np.sum((X_d - recon_raw) ** 2))
        frobenius_band = float(np.sum((X_d - recon_band) ** 2))
        signal_total = float(np.sum(X_d ** 2))

        band_contributions.append({
            "distance": int(d), "n_features": int(mask.sum()),
            "frobenius_raw": frobenius_raw,
            "frobenius_band": frobenius_band,
            "signal_total": signal_total,
            "rel_error_raw": frobenius_raw / signal_total if signal_total > 0 else np.nan,
            "rel_error_band": frobenius_band / signal_total if signal_total > 0 else np.nan,
        })

    pd.DataFrame(band_contributions).to_csv(
        os.path.join(args.outdir, "objective_contribution_by_band.csv"), index=False)

    # --- Analysis 3: Distance-range-specific NMF ---
    print("\n--- 3. Distance-range-specific NMF ---")
    range_results = []
    for d_start, d_end, label in [
        (0, 2, "near_0-2"), (3, 10, "mid_3-10"),
        (11, 25, "far_11-25"), (26, 50, "distant_26-50"),
        (0, 50, "all"),
    ]:
        mask = (distances >= d_start) & (distances <= d_end)
        n_feat = mask.sum()
        if n_feat < K:
            continue

        X_range = X_mix[mask, :]
        d_range = distances[mask]

        # StdNMF on this range
        H_s, _ = run_stdnmf(X_range, K, seed=args.seed)
        met_s = evaluate(H_s, true_fracs)

        # RIPHAMMER on this range
        H_r, _, _ = run_riphammer(X_range, d_range, K, seed=args.seed)
        met_r = evaluate(H_r, true_fracs)

        range_results.append({
            "range": label, "d_start": d_start, "d_end": d_end,
            "n_features": n_feat,
            "stdnmf_MAE": met_s["MAE"], "stdnmf_r": met_s["mean_pearson_r"],
            "riphammer_MAE": met_r["MAE"], "riphammer_r": met_r["mean_pearson_r"],
        })
        print(f"  {label} (n={n_feat}): StdNMF MAE={met_s['MAE']:.4f}, "
              f"RIPHAMMER MAE={met_r['MAE']:.4f}")

    pd.DataFrame(range_results).to_csv(
        os.path.join(args.outdir, "distance_range_nmf.csv"), index=False)

    # --- Analysis 4: Leave-one-band-out ---
    print("\n--- 4. Leave-one-band-out analysis ---")
    lobo_results = []
    for d_leave in unique_d:
        mask_keep = distances != d_leave
        n_removed = np.sum(distances == d_leave)
        if mask_keep.sum() < K:
            continue

        X_lobo = X_mix[mask_keep, :]
        d_lobo = distances[mask_keep]

        H_r, _, _ = run_riphammer(X_lobo, d_lobo, K, seed=args.seed)
        met = evaluate(H_r, true_fracs)

        lobo_results.append({
            "left_out_distance": int(d_leave),
            "n_removed": int(n_removed),
            "MAE": met["MAE"], "mean_r": met["mean_pearson_r"],
        })
        if d_leave <= 5 or d_leave % 10 == 0:
            print(f"  leave-out d={d_leave} (n={n_removed}): "
                  f"MAE={met['MAE']:.4f}, r={met['mean_pearson_r']:.4f}")

    pd.DataFrame(lobo_results).to_csv(
        os.path.join(args.outdir, "leave_one_band_out.csv"), index=False)

    print(f"\n[saved] {args.outdir}/ (4 CSV files)")


if __name__ == "__main__":
    main()
