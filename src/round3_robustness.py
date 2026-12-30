#!/usr/bin/env python3
"""Round 3: Robustness tests - Poisson noise, different alpha, rare cell types.

Tests the promising methods under realistic conditions.
Runs on chr19 for speed.

Usage:
  python -I src/round3_robustness.py --sim-dir output/simulation_100000 \
    --outdir results/round3 --n-repeats 5
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF as skNMF

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1,
)
from experimental.beta_nmf import BetaMultibandNMF
from experimental.hybrid_nmf import TwoStageNMF
from experimental.anchor_nmf import robust_spa, estimate_H_from_anchors
from experimental.thunder_reimpl import run_thunder_python


def load_simulation_chr(sim_dir, chromosomes):
    X_bulk = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(sim_dir, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"]
    )
    cells = pd.read_csv(
        os.path.join(sim_dir, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"]
    )
    mask = features["chr"].isin(chromosomes)
    X_bulk = X_bulk[mask]
    features = features[mask].reset_index(drop=True)
    distances = (features["bin_j"] - features["bin_i"]).values
    pure_types = ["CD4_SP_thymocyte", "DN_thymocyte",
                  "DP_thymocyte", "Mature_Treg_GFP"]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    X_pure = X_bulk[:, pure_idx]
    return X_pure, distances


def generate_mixtures_custom(X_pure, n_mix, alpha, rng, rare_fraction=None):
    """Generate mixtures with optional rare cell type.

    If rare_fraction is set, the last cell type gets at most that fraction.
    """
    K = X_pure.shape[1]
    if rare_fraction is None:
        fracs = rng.dirichlet(np.ones(K) * alpha, size=n_mix)
    else:
        fracs = np.zeros((n_mix, K))
        for i in range(n_mix):
            # Last component is rare
            rare_f = rng.uniform(0, rare_fraction)
            remaining = rng.dirichlet(np.ones(K - 1) * alpha)
            fracs[i, :-1] = remaining * (1 - rare_f)
            fracs[i, -1] = rare_f
    X_mix = X_pure @ fracs.T
    return X_mix, fracs  # fracs is (n_mix, K)


def add_poisson_noise(X_mix, depth_factor=1.0, rng=None):
    """Add Poisson sampling noise."""
    if rng is None:
        rng = np.random.RandomState(42)
    X_scaled = X_mix * depth_factor
    X_noisy = rng.poisson(np.maximum(X_scaled, 0)).astype(np.float64)
    return X_noisy


def evaluate(H_est, true_fracs, method, elapsed, rep, extra=None):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T  # (M, K_fit)
    K_fit = H_T.shape[1]
    K_true = true_fracs.shape[1]
    if K_fit != K_true:
        # Pad/truncate for comparison
        from scipy.stats import pearsonr
        min_K = min(K_fit, K_true)
        # Use correlation-based matching on min_K components
        corr_mat = np.zeros((K_fit, K_true))
        for i in range(K_fit):
            for j in range(K_true):
                r, _ = pearsonr(H_T[:, i], true_fracs[:, j])
                corr_mat[i, j] = r if not np.isnan(r) else 0
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(-corr_mat)
        # Compute MAE only on matched components
        mae_parts = []
        for ri, ci in zip(row_ind, col_ind):
            mae_parts.append(np.mean(np.abs(H_T[:, ri] - true_fracs[:, ci])))
        result = {
            "method": method, "repeat": rep,
            "MAE": float(np.mean(mae_parts)),
            "RMSE": float(np.nan),
            "mean_pearson_r": float(np.mean([corr_mat[r, c] for r, c in zip(row_ind, col_ind)])),
            "elapsed_seconds": elapsed,
        }
        if extra:
            result.update(extra)
        return result
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    result = {
        "method": method, "repeat": rep,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }
    if extra:
        result.update(extra)
    return result


def run_methods(X_mix, distances, K, true_fracs, rep, seed, max_iter=300):
    """Run all promising methods and return results list."""
    results = []

    def ev(H, name, t0, extra=None):
        r = evaluate(H, true_fracs, name, time.time()-t0, rep, extra)
        results.append(r)
        mae_s = f"{r['MAE']:.4f}" if not np.isnan(r['MAE']) else "NaN"
        print(f"    {name:28s}: MAE={mae_s}", flush=True)

    # StdNMF
    t0 = time.time()
    sk = skNMF(n_components=K, init="random", random_state=seed, max_iter=max_iter)
    sk.fit_transform(np.maximum(X_mix, 0))
    ev(sk.components_, "StdNMF", t0)

    # RIPHAMMER
    import riphammer
    t0 = time.time()
    rip = riphammer.MultibandNMF(
        n_components=K, max_iter=max_iter, random_state=seed,
        mode="single", normalize_h=True, normalize_bands=True,
    )
    rip.fit(X_mix, distances, verbose=False)
    ev(rip.H_, "RIPHAMMER", t0)

    # KL multiband
    t0 = time.time()
    kl = BetaMultibandNMF(
        n_components=K, beta=1.0, max_iter=max_iter,
        random_state=seed, normalize_h=True, normalize_bands=True,
    )
    kl.fit(X_mix, distances, verbose=False)
    ev(kl.H_, "KL_multiband", t0)

    # FS+KL 15%
    t0 = time.time()
    fs = TwoStageNMF(
        n_components=K, beta=1.0, max_iter=max_iter,
        random_state=seed, fs_method="entropy",
        fs_scope="per_band", fs_fraction=0.15,
    )
    fs.fit(X_mix, distances, verbose=False)
    ev(fs.H_, "FS_ent+KL_15pct", t0)

    # FS+KL 30%
    t0 = time.time()
    fs30 = TwoStageNMF(
        n_components=K, beta=1.0, max_iter=max_iter,
        random_state=seed, fs_method="entropy",
        fs_scope="per_band", fs_fraction=0.30,
    )
    fs30.fit(X_mix, distances, verbose=False)
    ev(fs30.H_, "FS_ent+KL_30pct", t0)

    # THUNDER Python
    t0 = time.time()
    H_tp, _, _, _ = run_thunder_python(X_mix, K, seed=seed, max_iter=max_iter)
    ev(H_tp, "THUNDER_py", t0)

    # Anchor
    t0 = time.time()
    try:
        _, profiles = robust_spa(X_mix, K, n_neighbors=10)
        H_a, info = estimate_H_from_anchors(profiles)
        ev(H_a, "Anchor_nn10", t0, {"anchor_success": info["success"]})
    except Exception:
        results.append({"method": "Anchor_nn10", "repeat": rep, "MAE": np.nan})
        print(f"    Anchor_nn10: FAILED", flush=True)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--M", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    outfile = os.path.join(args.outdir, "robustness_results.csv")

    print("Loading chr19 data...", flush=True)
    X_pure, distances = load_simulation_chr(args.sim_dir, ["chr19"])
    K = X_pure.shape[1]
    N = X_pure.shape[0]
    print(f"  {N} features, K={K}", flush=True)

    all_results = []

    # === Test 1: Alpha dependence ===
    for alpha in [0.5, 1.0, 2.0, 5.0]:
        print(f"\n{'='*60}")
        print(f"Alpha={alpha} (noiseless)")
        print(f"{'='*60}", flush=True)
        for rep in range(args.n_repeats):
            rng = np.random.RandomState(rep * 1000 + 42)
            X_mix, fracs = generate_mixtures_custom(X_pure, args.M, alpha, rng)
            rs = run_methods(X_mix, distances, K, fracs, rep, seed=rep)
            for r in rs:
                r["alpha"] = alpha
                r["condition"] = f"noiseless_a{alpha}"
            all_results.extend(rs)
        pd.DataFrame(all_results).to_csv(outfile, index=False)

    # === Test 2: Poisson noise at different depths ===
    alpha = 1.0
    for depth in [1.0, 10.0, 100.0]:
        print(f"\n{'='*60}")
        print(f"Poisson noise, depth={depth}")
        print(f"{'='*60}", flush=True)
        for rep in range(args.n_repeats):
            rng = np.random.RandomState(rep * 1000 + 42)
            X_mix, fracs = generate_mixtures_custom(X_pure, args.M, alpha, rng)
            X_noisy = add_poisson_noise(X_mix, depth_factor=depth,
                                         rng=np.random.RandomState(rep + 999))
            rs = run_methods(X_noisy, distances, K, fracs, rep, seed=rep)
            for r in rs:
                r["alpha"] = alpha
                r["condition"] = f"poisson_d{depth}"
            all_results.extend(rs)
        pd.DataFrame(all_results).to_csv(outfile, index=False)

    # === Test 3: Rare cell type ===
    print(f"\n{'='*60}")
    print(f"Rare cell type (last type < 5%)")
    print(f"{'='*60}", flush=True)
    for rep in range(args.n_repeats):
        rng = np.random.RandomState(rep * 1000 + 42)
        X_mix, fracs = generate_mixtures_custom(
            X_pure, args.M, alpha=1.0, rng=rng, rare_fraction=0.05
        )
        rs = run_methods(X_mix, distances, K, fracs, rep, seed=rep)
        for r in rs:
            r["alpha"] = 1.0
            r["condition"] = "rare_5pct"
        all_results.extend(rs)
    pd.DataFrame(all_results).to_csv(outfile, index=False)

    # === Test 4: K mismatch ===
    print(f"\n{'='*60}")
    print(f"K mismatch (true K=4, fit K=3 and K=5)")
    print(f"{'='*60}", flush=True)
    for K_fit in [3, 5]:
        for rep in range(args.n_repeats):
            rng = np.random.RandomState(rep * 1000 + 42)
            X_mix, fracs = generate_mixtures_custom(X_pure, args.M, 1.0, rng)
            rs = run_methods(X_mix, distances, K_fit, fracs, rep, seed=rep)
            for r in rs:
                r["alpha"] = 1.0
                r["condition"] = f"K_mismatch_{K_fit}"
                r["K_fit"] = K_fit
                r["K_true"] = K
            all_results.extend(rs)
    pd.DataFrame(all_results).to_csv(outfile, index=False)

    # Summary
    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}")
    print("ROBUSTNESS SUMMARY")
    print(f"{'='*60}")
    for cond in df["condition"].unique():
        sub = df[df["condition"] == cond]
        summary = sub.groupby("method")["MAE"].agg(["mean", "std"]).sort_values("mean")
        print(f"\n{cond}:")
        print(summary.to_string())
    print(f"\nResults saved to {outfile}")


if __name__ == "__main__":
    main()
