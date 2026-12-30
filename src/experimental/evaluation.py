"""Common evaluation utilities for Round 3 experiments."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment, nnls
import time
import tracemalloc


def hungarian_match_corr(H_est, H_true):
    """Hungarian matching maximizing sum of Pearson correlations.

    Parameters
    ----------
    H_est : (K, M) estimated mixing coefficients
    H_true : (K, M) true mixing fractions

    Returns
    -------
    perm : (K,) array mapping estimated component i -> true type perm[i]
    mean_corr : float
    """
    K = H_est.shape[0]
    cost = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            si = np.std(H_est[i])
            sj = np.std(H_true[j])
            if si > 1e-12 and sj > 1e-12:
                r, _ = stats.pearsonr(H_est[i], H_true[j])
                cost[i, j] = -r
            else:
                cost[i, j] = 0.0
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = col_ind[np.argsort(row_ind)]
    mean_corr = -cost[row_ind, col_ind].mean()
    return perm, mean_corr


def hungarian_match_mae(H_est, H_true):
    """Hungarian matching minimizing MAE.

    Parameters
    ----------
    H_est : (K, M)
    H_true : (K, M)
    """
    K = H_est.shape[0]
    cost = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            cost[i, j] = np.mean(np.abs(H_est[i] - H_true[j]))
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = col_ind[np.argsort(row_ind)]
    return perm


def apply_perm_H(H, perm):
    """Reorder rows of H (K, M) so row k corresponds to true type k."""
    return H[np.argsort(perm)]


def compute_metrics(H_est, H_true, perm):
    """Compute MAE, RMSE, per-type correlations after permutation.

    Parameters
    ----------
    H_est : (K, M) estimated
    H_true : (K, M) true
    perm : (K,) permutation from hungarian_match_corr
    """
    H_perm = apply_perm_H(H_est, perm)
    K, M = H_perm.shape

    mae = float(np.mean(np.abs(H_perm - H_true)))
    rmse = float(np.sqrt(np.mean((H_perm - H_true) ** 2)))

    per_r, per_rho, per_mae = [], [], []
    for k in range(K):
        si, sj = np.std(H_perm[k]), np.std(H_true[k])
        if si > 1e-12 and sj > 1e-12:
            r, _ = stats.pearsonr(H_perm[k], H_true[k])
            rho, _ = stats.spearmanr(H_perm[k], H_true[k])
        else:
            r, rho = np.nan, np.nan
        per_r.append(float(r))
        per_rho.append(float(rho))
        per_mae.append(float(np.mean(np.abs(H_perm[k] - H_true[k]))))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "mean_pearson_r": float(np.nanmean(per_r)),
        "mean_spearman_rho": float(np.nanmean(per_rho)),
        "per_type_pearson_r": per_r,
        "per_type_MAE": per_mae,
    }


def normalize_H_colsum1(H):
    """Normalize H (K, M) so each column sums to 1."""
    cs = H.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H / cs


def generate_mixtures(pure_X, n_mix, alpha, rng):
    """Generate synthetic mixtures.

    Parameters
    ----------
    pure_X : (N, K) pure sample feature matrix
    n_mix : int
    alpha : float, Dirichlet concentration
    rng : np.random.RandomState

    Returns
    -------
    X_mix : (N, n_mix)
    fractions : (K, n_mix) true fractions
    """
    K = pure_X.shape[1]
    fracs = rng.dirichlet(np.ones(K) * alpha, size=n_mix)  # (n_mix, K)
    X_mix = pure_X @ fracs.T  # (N, n_mix)
    return X_mix, fracs.T  # fracs is (K, n_mix)


def nnls_reconstruct_W(X_mix, H):
    """Reconstruct W from X and H using per-feature NNLS.

    Parameters
    ----------
    X_mix : (N, M) mixture data
    H : (K, M) mixing coefficients

    Returns
    -------
    W : (N, K) reconstructed basis
    """
    N = X_mix.shape[0]
    K = H.shape[0]
    W = np.zeros((N, K))
    for i in range(N):
        w, _ = nnls(H.T, X_mix[i])
        W[i] = w
    return W


def evaluate_contact_reconstruction(W_est, W_true, distances):
    """Evaluate contact map reconstruction quality.

    Parameters
    ----------
    W_est : (N, K) estimated basis
    W_true : (N, K) true pure sample data
    distances : (N,) genomic distances
    """
    K = W_est.shape[1]
    overall_r = []
    for k in range(K):
        mask = W_true[:, k] > 0
        if mask.sum() > 10:
            r, _ = stats.pearsonr(W_est[mask, k], W_true[mask, k])
            overall_r.append(r)

    unique_d = np.unique(distances)
    dist_r = {}
    for d in unique_d:
        idx = distances == d
        if idx.sum() < 5:
            continue
        rs = []
        for k in range(K):
            if np.std(W_est[idx, k]) > 1e-12 and np.std(W_true[idx, k]) > 1e-12:
                r, _ = stats.pearsonr(W_est[idx, k], W_true[idx, k])
                rs.append(r)
        if rs:
            dist_r[int(d)] = float(np.mean(rs))

    return {
        "contact_r": float(np.mean(overall_r)) if overall_r else np.nan,
        "distance_stratified_r": dist_r,
    }


def create_small_test_data(N_per_band=50, K=4, M=20, n_bands=10,
                           alpha=1.0, seed=42, specificity=0.3):
    """Create small synthetic test data with known ground truth.

    Parameters
    ----------
    N_per_band : int
        Features per distance band.
    K : int
        Number of cell types.
    M : int
        Number of mixture samples.
    n_bands : int
        Number of distance bands.
    alpha : float
        Dirichlet concentration for mixtures.
    seed : int
    specificity : float
        Fraction of features that are cell-type-specific.

    Returns
    -------
    dict with X_pure, X_mix, H_true, W_true, distances, feature_indices
    """
    rng = np.random.RandomState(seed)
    N = N_per_band * n_bands
    distances = np.repeat(np.arange(n_bands), N_per_band)

    W_true = np.zeros((N, K))
    for d in range(n_bands):
        idx = np.where(distances == d)[0]
        n_feat = len(idx)
        n_specific = max(1, int(n_feat * specificity))
        n_common = n_feat - n_specific

        base = rng.exponential(10.0 / (d + 1), size=(n_common, K))
        W_true[idx[:n_common]] = base

        for s in range(n_specific):
            dominant_k = s % K
            w = rng.exponential(1.0 / (d + 1), size=K)
            w[dominant_k] = rng.exponential(20.0 / (d + 1))
            W_true[idx[n_common + s]] = w

    H_true = rng.dirichlet(np.ones(K) * alpha, size=M).T  # (K, M)
    X_mix = W_true @ H_true  # (N, M)

    return {
        "X_pure": W_true,
        "X_mix": X_mix,
        "H_true": H_true,
        "W_true": W_true,
        "distances": distances,
        "K": K,
        "M": M,
        "N": N,
        "n_bands": n_bands,
    }


def create_noisy_test_data(base_data, noise_type="poisson", depth_factor=100.0,
                           seed=None):
    """Add noise to test data.

    Parameters
    ----------
    base_data : dict from create_small_test_data
    noise_type : str, "poisson" or "gaussian"
    depth_factor : float, scaling for Poisson noise
    """
    rng = np.random.RandomState(seed)
    X = base_data["X_mix"].copy()

    if noise_type == "poisson":
        X_scaled = X * depth_factor
        X_noisy = rng.poisson(np.maximum(X_scaled, 0)).astype(np.float64)
        X_noisy /= depth_factor
    elif noise_type == "gaussian":
        noise = rng.normal(0, 0.01, size=X.shape)
        X_noisy = np.maximum(X + noise, 0)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    result = dict(base_data)
    result["X_mix"] = X_noisy
    result["noise_type"] = noise_type
    return result


class BenchmarkTimer:
    """Context manager for timing + memory tracking."""

    def __init__(self):
        self.elapsed = None
        self.peak_memory_mb = None

    def __enter__(self):
        tracemalloc.start()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start
        _, self.peak_memory_mb = tracemalloc.get_traced_memory()
        self.peak_memory_mb /= 1024 * 1024
        tracemalloc.stop()
