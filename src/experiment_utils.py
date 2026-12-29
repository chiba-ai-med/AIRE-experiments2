#!/usr/bin/env python3
"""Common utilities for additional experiments."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment, nnls


def hungarian_match_corr(H_mat, true_mat):
    """Hungarian matching maximizing sum of Pearson correlations.

    Parameters
    ----------
    H_mat : (M, K) estimated fractions (each row sums to ~1)
    true_mat : (M, K) true fractions

    Returns
    -------
    perm : (K,) array, perm[i] = cell type index for component i
    mean_corr : float
    """
    K = H_mat.shape[1]
    cost = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            si, sj = np.std(H_mat[:, i]), np.std(true_mat[:, j])
            if si > 1e-12 and sj > 1e-12:
                r, _ = stats.pearsonr(H_mat[:, i], true_mat[:, j])
                cost[i, j] = -r
            else:
                cost[i, j] = 0.0
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = col_ind[np.argsort(row_ind)]
    mean_corr = -cost[row_ind, col_ind].mean()
    return perm, mean_corr


def hungarian_match_mae(H_mat, true_mat):
    """Hungarian matching minimizing MAE."""
    K = H_mat.shape[1]
    cost = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            cost[i, j] = np.mean(np.abs(H_mat[:, i] - true_mat[:, j]))
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = col_ind[np.argsort(row_ind)]
    return perm


def apply_perm(H_mat, perm):
    """Reorder columns of H_mat so column k = component for cell type k."""
    inv_perm = np.argsort(perm)
    return H_mat[:, inv_perm]


def compute_full_metrics(H_mat, true_mat, perm):
    """Compute MAE, RMSE, per-type correlations after permutation."""
    K = H_mat.shape[1]
    H_perm = apply_perm(H_mat, perm)

    mae = float(np.mean(np.abs(H_perm - true_mat)))
    rmse = float(np.sqrt(np.mean((H_perm - true_mat) ** 2)))

    per_r, per_rho, per_mae, per_bias = [], [], [], []
    for k in range(K):
        si, sj = np.std(H_perm[:, k]), np.std(true_mat[:, k])
        if si > 1e-12 and sj > 1e-12:
            r, _ = stats.pearsonr(H_perm[:, k], true_mat[:, k])
            rho, _ = stats.spearmanr(H_perm[:, k], true_mat[:, k])
        else:
            r, rho = np.nan, np.nan
        per_r.append(float(r))
        per_rho.append(float(rho))
        per_mae.append(float(np.mean(np.abs(H_perm[:, k] - true_mat[:, k]))))
        per_bias.append(float(np.mean(H_perm[:, k] - true_mat[:, k])))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "mean_pearson_r": float(np.nanmean(per_r)),
        "mean_spearman_rho": float(np.nanmean(per_rho)),
        "per_type_pearson_r": per_r,
        "per_type_spearman_rho": per_rho,
        "per_type_MAE": per_mae,
        "per_type_bias": per_bias,
    }


def normalize_H_colsum1(H):
    """Normalize H so each column sums to 1."""
    cs = H.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H / cs


def normalize_H_rowsum1(H):
    """Normalize H so each row (sample) sums to 1. H is (K, M) or (M, K)."""
    if H.shape[0] > H.shape[1]:
        rs = H.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        return H / rs
    else:
        cs = H.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return H / cs


def nnls_calibrate(H_full, pure_indices):
    """Calibrate fractions via NNLS using pure sample columns.

    Parameters
    ----------
    H_full : (K, M) coefficient matrix
    pure_indices : list of int, indices of pure samples in H_full

    Returns
    -------
    fracs : (M_mix, K) estimated fractions for non-pure samples
    """
    K = H_full.shape[0]
    H_pure = H_full[:, pure_indices]  # (K, K)
    mix_indices = [i for i in range(H_full.shape[1]) if i not in pure_indices]
    H_mix = H_full[:, mix_indices]  # (K, M_mix)

    fracs = []
    for j in range(H_mix.shape[1]):
        f, _ = nnls(H_pure, H_mix[:, j])
        s = f.sum()
        fracs.append(f / s if s > 0 else f)
    return np.array(fracs)  # (M_mix, K)


def auto_pure_separation(H_mat, K):
    """Compute pure separation metrics from H.

    Parameters
    ----------
    H_mat : (M, K) normalized fraction estimates

    Returns
    -------
    dict with detailed pure separation metrics
    """
    M = H_mat.shape[0]
    dominant = np.argmax(H_mat, axis=1)
    max_vals = np.max(H_mat, axis=1)

    sorted_vals = np.sort(H_mat, axis=1)[:, ::-1]
    gaps = sorted_vals[:, 0] - sorted_vals[:, 1]

    entropies = []
    for m in range(M):
        p = H_mat[m]
        p = p[p > 0]
        entropies.append(float(-np.sum(p * np.log(p + 1e-20))))

    unique_dominant = len(set(dominant))

    return {
        "n_unique_dominant": unique_dominant,
        "max_coefficient_mean": float(max_vals.mean()),
        "max_coefficient_min": float(max_vals.min()),
        "gap_mean": float(np.mean(gaps)),
        "gap_min": float(np.min(gaps)),
        "entropy_mean": float(np.mean(entropies)),
        "entropy_max": float(np.max(entropies)),
    }


def generate_mixtures(pure_X, n_mix, alpha, rng):
    """Generate synthetic mixtures from pure sample contact maps.

    Parameters
    ----------
    pure_X : (N, K) pure sample feature matrix
    n_mix : int
    alpha : float, Dirichlet concentration parameter
    rng : np.random.RandomState

    Returns
    -------
    X_mix : (N, n_mix) mixture feature matrix
    fractions : (n_mix, K) true mixing fractions
    """
    K = pure_X.shape[1]
    fractions = rng.dirichlet(np.ones(K) * alpha, size=n_mix)
    X_mix = pure_X @ fractions.T  # (N, n_mix)
    return X_mix, fractions
