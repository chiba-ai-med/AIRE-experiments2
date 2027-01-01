#!/usr/bin/env python3
"""Round 5 Section 3: Common-loss solution selection.

Instead of using per-band loss from Stage 2 to select the best restart,
compute loss on ALL features (not just selected) for each restart.

7 loss variants:
  L1: Stage2 band loss (current, restricted to selected features)
  L2: Common Frobenius loss (all features, NNLS W recovery)
  L3: Common KL loss (all features, NNLS W recovery)
  L4: Common β=1.5 loss
  L5: Common β=0.5 loss
  L6: Mixture correlation (Pearson r between X and W@H)
  L7: Common Frobenius on distance-normalized features

For each loss variant, select the restart with lowest loss from N restarts,
then evaluate deconvolution accuracy.

Usage:
  python -I src/round5_common_loss.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/common_loss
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
from scipy import stats
from scipy.optimize import nnls

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import _group_by_distance, _normalize_bands, _beta_divergence_value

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


def recover_W_nnls(X, H):
    """Recover W via NNLS for all features."""
    N = X.shape[0]
    K = H.shape[0]
    W = np.zeros((N, K))
    for i in range(N):
        w, _ = nnls(H.T, X[i])
        W[i] = w
    return W


def compute_common_losses(X_mix, H, distances, bandwidth=5):
    """Compute 7 loss variants for a given H on full data."""
    N, M = X_mix.shape
    K = H.shape[0]

    # NNLS recovery
    W = recover_W_nnls(X_mix, H)
    WH = W @ H

    # L2: Common Frobenius
    l2_frob = 0.5 * np.sum((X_mix - WH) ** 2)

    # L3: Common KL
    eps = 1e-10
    WH_safe = np.maximum(WH, eps)
    X_safe = np.maximum(X_mix, eps)
    l3_kl = np.sum(X_safe * np.log(X_safe / WH_safe) - X_safe + WH_safe)

    # L4: β=1.5
    l4_b15 = _beta_divergence_value(X_mix, WH, 1.5)

    # L5: β=0.5
    l5_b05 = _beta_divergence_value(X_mix, WH, 0.5)

    # L6: Mixture correlation
    flat_x = X_mix.ravel()
    flat_wh = WH.ravel()
    if np.std(flat_x) > 1e-12 and np.std(flat_wh) > 1e-12:
        l6_corr = -stats.pearsonr(flat_x, flat_wh)[0]  # negate for minimization
    else:
        l6_corr = 0.0

    # L7: Frobenius on distance-normalized features
    band_indices = _group_by_distance(distances, bandwidth)
    X_bands = _normalize_bands(X_mix, band_indices)
    W_bands = {}
    for d, idx in band_indices.items():
        W_bands[d] = W[idx]
    l7_norm_frob = sum(
        0.5 * np.sum((X_bands[d] - W_bands[d] @ H) ** 2)
        for d in band_indices
    )

    return {
        "L2_common_frob": l2_frob,
        "L3_common_kl": l3_kl,
        "L4_common_b15": l4_b15,
        "L5_common_b05": l5_b05,
        "L6_neg_corr": l6_corr,
        "L7_norm_frob": l7_norm_frob,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--chr19-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]

    if args.chr19_only:
        features = pd.read_csv(
            os.path.join(args.sim_dir, "features.tsv"), sep="\t", header=None,
            names=["chr", "bin_i", "bin_j"],
        )
        chr19_mask = (features["chr"] == "chr19").values
        X_pure = X_pure[chr19_mask]
        distances = distances[chr19_mask]
        print(f"chr19 only: {X_pure.shape[0]} features", flush=True)

    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    all_per_run = []
    outfile = os.path.join(args.outdir, "common_loss_selection.csv")
    per_run_file = os.path.join(args.outdir, "per_run_losses.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed}", flush=True)

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # Run N restarts
        all_H = []
        all_stage2_loss = []
        for r in range(args.n_runs):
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
            all_stage2_loss.append(loss)

        print(f"  {args.n_runs} runs done. Stage2 loss range: "
              f"[{min(all_stage2_loss):.4f}, {max(all_stage2_loss):.4f}]", flush=True)

        # Compute common losses for each run
        per_run_data = []
        for r in range(args.n_runs):
            H = all_H[r]
            common = compute_common_losses(X_mix, H, distances)

            # True MAE (oracle, for correlation analysis only)
            H_norm = normalize_H_colsum1(H)
            perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
            m = compute_full_metrics(H_norm.T, true_fracs, perm)

            row = {
                "seed": seed, "run": r,
                "L1_stage2_loss": all_stage2_loss[r],
                "true_MAE": m["MAE"],
                "true_r": m["mean_pearson_r"],
            }
            row.update(common)
            per_run_data.append(row)

        per_run_df = pd.DataFrame(per_run_data)
        all_per_run.append(per_run_df)

        # For each loss variant, select best run and evaluate
        loss_cols = ["L1_stage2_loss", "L2_common_frob", "L3_common_kl",
                     "L4_common_b15", "L5_common_b05", "L6_neg_corr",
                     "L7_norm_frob"]

        # Oracle: best by true MAE
        oracle_idx = per_run_df["true_MAE"].idxmin()
        oracle_mae = per_run_df.loc[oracle_idx, "true_MAE"]
        all_results.append({
            "seed": seed, "selection": "Oracle_MAE",
            "MAE": oracle_mae, "selected_run": int(oracle_idx),
        })
        print(f"  Oracle MAE: {oracle_mae:.5f} (run {oracle_idx})", flush=True)

        for loss_col in loss_cols:
            best_idx = per_run_df[loss_col].idxmin()
            selected_mae = per_run_df.loc[best_idx, "true_MAE"]
            all_results.append({
                "seed": seed, "selection": loss_col,
                "MAE": selected_mae, "selected_run": int(best_idx),
            })
            print(f"  {loss_col:20s}: MAE={selected_mae:.5f} (run {best_idx})",
                  flush=True)

        # Spearman correlation between each loss and true MAE
        print("  Loss-MAE Spearman correlations:", flush=True)
        for loss_col in loss_cols:
            rho, p = stats.spearmanr(per_run_df[loss_col], per_run_df["true_MAE"])
            print(f"    {loss_col:20s}: rho={rho:.3f} p={p:.4f}", flush=True)

    # Save results
    result_df = pd.DataFrame(all_results)
    result_df.to_csv(outfile, index=False)

    combined_per_run = pd.concat(all_per_run, ignore_index=True)
    combined_per_run.to_csv(per_run_file, index=False)

    # Summary
    print(f"\n{'='*60}", flush=True)
    print("=== Summary: Mean MAE by selection method ===", flush=True)
    summary = result_df.groupby("selection").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)

    # Overall Spearman correlation
    print("\n=== Overall loss-MAE Spearman ===", flush=True)
    loss_cols_check = ["L1_stage2_loss", "L2_common_frob", "L3_common_kl",
                       "L4_common_b15", "L5_common_b05", "L6_neg_corr",
                       "L7_norm_frob"]
    for lc in loss_cols_check:
        rho, p = stats.spearmanr(combined_per_run[lc], combined_per_run["true_MAE"])
        print(f"  {lc:20s}: rho={rho:.3f} p={p:.6f}", flush=True)

    print(f"\nSaved to {outfile} and {per_run_file}", flush=True)


if __name__ == "__main__":
    main()
