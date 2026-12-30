#!/usr/bin/env python3
"""Leave-one-band-out analysis only (§5 supplement)."""
import os
import sys
import numpy as np
import pandas as pd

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
    return model.H_


def evaluate(H, true_frac):
    H_norm = normalize_H_colsum1(H)
    H_mix = H_norm.T
    perm, mc = hungarian_match_corr(H_mix, true_frac)
    return compute_full_metrics(H_mix, true_frac, perm)


def main():
    sim_dir = "output/simulation_100000"
    outdir = "results/band_mechanism"
    os.makedirs(outdir, exist_ok=True)

    X_full = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])
    distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)

    K = 4
    X_pure = X_full[:, :K]
    rng = np.random.RandomState(42)
    X_mix, true_fracs = generate_mixtures(X_pure, 20, 1.0, rng)
    unique_d = np.unique(distances)

    # Baseline: all bands
    H_all = run_riphammer(X_mix, distances, K, seed=42)
    met_all = evaluate(H_all, true_fracs)
    print(f"Baseline (all bands): MAE={met_all['MAE']:.4f}, r={met_all['mean_pearson_r']:.4f}")

    rows = []
    for d_leave in unique_d:
        mask_keep = distances != d_leave
        n_removed = int(np.sum(~mask_keep))
        X_lobo = X_mix[mask_keep, :]
        d_lobo = distances[mask_keep]
        H_r = run_riphammer(X_lobo, d_lobo, K, seed=42)
        met = evaluate(H_r, true_fracs)
        rows.append({
            "left_out_distance": int(d_leave), "n_removed": n_removed,
            "MAE": met["MAE"], "mean_r": met["mean_pearson_r"],
        })
        if d_leave <= 5 or d_leave % 10 == 0:
            print(f"  leave-out d={d_leave} (n={n_removed}): MAE={met['MAE']:.4f}, r={met['mean_pearson_r']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "leave_one_band_out.csv"), index=False)
    print(f"\n[saved] {outdir}/leave_one_band_out.csv ({len(df)} rows)")


if __name__ == "__main__":
    main()
