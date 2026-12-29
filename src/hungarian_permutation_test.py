#!/usr/bin/env python3
"""Hungarian matching permutation test for RIPHAMMER deconvolution results.

Tests whether the observed correlation between estimated and true fractions
significantly exceeds what Hungarian matching alone can produce from random data.

Usage:
  python src/hungarian_permutation_test.py --H <H.tsv> --true-fractions <fractions.tsv> \
    --outdir <dir> --dataset <name> --n-perms 10000 [--seed 42]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment


def hungarian_match(H_mat, true_mat):
    """Find best component-to-celltype mapping via Hungarian algorithm.

    Parameters
    ----------
    H_mat : (M, K) estimated fractions
    true_mat : (M, K) true fractions

    Returns
    -------
    perm : array of shape (K,) mapping component i to cell type perm[i]
    """
    K = H_mat.shape[1]
    cost = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            if np.std(H_mat[:, i]) > 1e-12 and np.std(true_mat[:, j]) > 1e-12:
                r, _ = stats.pearsonr(H_mat[:, i], true_mat[:, j])
                cost[i, j] = -r
            else:
                cost[i, j] = 0.0
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = col_ind[np.argsort(row_ind)]
    return perm


def compute_metrics(H_mat, true_mat, perm):
    """Compute MAE, RMSE, mean Pearson r after applying permutation."""
    K = H_mat.shape[1]
    H_perm = H_mat[:, np.argsort(perm)]

    mae = np.mean(np.abs(H_perm - true_mat))
    rmse = np.sqrt(np.mean((H_perm - true_mat) ** 2))

    rs = []
    for k in range(K):
        if np.std(H_perm[:, k]) > 1e-12 and np.std(true_mat[:, k]) > 1e-12:
            r, _ = stats.pearsonr(H_perm[:, k], true_mat[:, k])
            rs.append(r)
    mean_r = np.mean(rs) if rs else np.nan

    return mae, rmse, mean_r


def run_permutation_test(H_mat, true_mat, n_perms, rng):
    """Run sample-permutation test.

    For each permutation:
    1. Shuffle sample order of true_mat (same permutation for all cell types)
    2. Re-run Hungarian matching on the shuffled data
    3. Compute metrics
    """
    M, K = true_mat.shape
    null_maes = np.zeros(n_perms)
    null_rmses = np.zeros(n_perms)
    null_rs = np.zeros(n_perms)

    total_perms = math.factorial(M)
    use_exact = total_perms <= n_perms

    if use_exact:
        from itertools import permutations
        all_perms = list(permutations(range(M)))
        actual_n = len(all_perms)
        null_maes = np.zeros(actual_n)
        null_rmses = np.zeros(actual_n)
        null_rs = np.zeros(actual_n)

        for i, p in enumerate(all_perms):
            true_shuffled = true_mat[list(p), :]
            perm = hungarian_match(H_mat, true_shuffled)
            mae, rmse, mean_r = compute_metrics(H_mat, true_shuffled, perm)
            null_maes[i] = mae
            null_rmses[i] = rmse
            null_rs[i] = mean_r
        return null_maes, null_rmses, null_rs, actual_n, True
    else:
        for i in range(n_perms):
            idx = rng.permutation(M)
            true_shuffled = true_mat[idx, :]
            perm = hungarian_match(H_mat, true_shuffled)
            mae, rmse, mean_r = compute_metrics(H_mat, true_shuffled, perm)
            null_maes[i] = mae
            null_rmses[i] = rmse
            null_rs[i] = mean_r
        return null_maes, null_rmses, null_rs, n_perms, False


def compute_baselines(true_mat, H_mat, K, M, rng, n_random=1000):
    """Compute baseline comparisons."""
    results = {}

    uniform = np.full((M, K), 1.0 / K)
    perm_u = hungarian_match(uniform, true_mat)
    mae_u, rmse_u, _ = compute_metrics(uniform, true_mat, perm_u)
    results["uniform_1/K"] = {"MAE": mae_u, "RMSE": rmse_u, "mean_r": np.nan}

    mean_comp = true_mat.mean(axis=0, keepdims=True).repeat(M, axis=0)
    perm_m = hungarian_match(mean_comp, true_mat)
    mae_m, rmse_m, _ = compute_metrics(mean_comp, true_mat, perm_m)
    results["oracle_mean"] = {"MAE": mae_m, "RMSE": rmse_m, "mean_r": np.nan}

    random_maes, random_rs = [], []
    for _ in range(n_random):
        rand_frac = rng.dirichlet(np.ones(K), size=M)
        perm_r = hungarian_match(rand_frac, true_mat)
        mae_r, _, mean_r = compute_metrics(rand_frac, true_mat, perm_r)
        random_maes.append(mae_r)
        random_rs.append(mean_r)
    results["random_dirichlet"] = {
        "MAE_mean": np.mean(random_maes),
        "MAE_std": np.std(random_maes),
        "mean_r_mean": np.nanmean(random_rs),
        "mean_r_std": np.nanstd(random_rs),
    }

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--H", required=True)
    parser.add_argument("--true-fractions", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--n-perms", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    H = np.loadtxt(args.H, delimiter="\t")
    true_frac = pd.read_csv(args.true_fractions, sep="\t", index_col=0)

    K = true_frac.shape[1]
    M = true_frac.shape[0]
    true_mat = true_frac.values

    # H from RIPHAMMER is (K, M). Normalize columns to sum to 1.
    if H.shape[0] == K and H.shape[1] == M:
        H_km = H
    elif H.shape[0] == M and H.shape[1] == K:
        H_km = H.T
    else:
        raise ValueError(f"H shape {H.shape} doesn't match K={K}, M={M}")

    col_sums = H_km.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1.0
    H_norm_km = H_km / col_sums  # (K, M), each column sums to 1
    H_norm = H_norm_km.T  # (M, K) for evaluation

    print(f"=== Hungarian Permutation Test: {args.dataset} ===")
    print(f"  K={K}, M={M}, n_perms={args.n_perms}")
    print(f"  H shape: {H.shape}, true shape: {true_mat.shape}")

    obs_perm = hungarian_match(H_norm, true_mat)
    obs_mae, obs_rmse, obs_r = compute_metrics(H_norm, true_mat, obs_perm)
    print(f"\n  Observed: MAE={obs_mae:.4f}, RMSE={obs_rmse:.4f}, mean_r={obs_r:.4f}")

    t0 = time.time()
    null_maes, null_rmses, null_rs, actual_n, is_exact = run_permutation_test(
        H_norm, true_mat, args.n_perms, rng)
    elapsed = time.time() - t0
    print(f"  Permutation test: {'exact' if is_exact else 'Monte Carlo'} "
          f"({actual_n} permutations, {elapsed:.1f}s)")

    # p-values with Monte Carlo correction
    b_mae = np.sum(null_maes <= obs_mae)
    b_r = np.sum(null_rs >= obs_r)
    if is_exact:
        p_mae = b_mae / actual_n
        p_r = b_r / actual_n
    else:
        p_mae = (b_mae + 1) / (actual_n + 1)
        p_r = (b_r + 1) / (actual_n + 1)

    print(f"\n  Null MAE: mean={np.mean(null_maes):.4f}, "
          f"median={np.median(null_maes):.4f}, sd={np.std(null_maes):.4f}")
    print(f"  Null r:   mean={np.nanmean(null_rs):.4f}, "
          f"median={np.nanmedian(null_rs):.4f}, sd={np.nanstd(null_rs):.4f}")
    print(f"  p(MAE)={p_mae:.6f}, p(r)={p_r:.6f}")

    baselines = compute_baselines(true_mat, H_norm, K, M, rng)
    print(f"\n  Baselines:")
    for name, vals in baselines.items():
        print(f"    {name}: {vals}")

    results = {
        "dataset": args.dataset,
        "K": K,
        "M": M,
        "n_perms": actual_n,
        "exact": is_exact,
        "seed": args.seed,
        "observed": {"MAE": obs_mae, "RMSE": obs_rmse, "mean_r": obs_r},
        "null_mae": {
            "mean": float(np.mean(null_maes)),
            "median": float(np.median(null_maes)),
            "std": float(np.std(null_maes)),
            "q025": float(np.percentile(null_maes, 2.5)),
            "q975": float(np.percentile(null_maes, 97.5)),
            "q99": float(np.percentile(null_maes, 99)),
        },
        "null_r": {
            "mean": float(np.nanmean(null_rs)),
            "median": float(np.nanmedian(null_rs)),
            "std": float(np.nanstd(null_rs)),
            "q025": float(np.nanpercentile(null_rs, 2.5)),
            "q975": float(np.nanpercentile(null_rs, 97.5)),
            "q01": float(np.nanpercentile(null_rs, 1)),
        },
        "p_value_mae": float(p_mae),
        "p_value_r": float(p_r),
        "effect_size_mae": float(obs_mae - np.mean(null_maes)),
        "effect_size_r": float(obs_r - np.nanmean(null_rs)),
        "baselines": {k: {kk: float(vv) if not np.isnan(vv) else None
                          for kk, vv in v.items()}
                      for k, v in baselines.items()},
        "elapsed_seconds": elapsed,
    }

    with open(os.path.join(args.outdir, f"permtest_{args.dataset}.json"), "w") as f:
        json.dump(results, f, indent=2)

    np.savez(os.path.join(args.outdir, f"permtest_{args.dataset}_null.npz"),
             null_maes=null_maes, null_rmses=null_rmses, null_rs=null_rs)

    print(f"\n  Saved to {args.outdir}/permtest_{args.dataset}.*")


if __name__ == "__main__":
    main()
