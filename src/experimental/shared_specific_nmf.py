"""Shared-specific basis separation for multiband NMF."""
import numpy as np


def estimate_background(X, distances, method="minimum"):
    """Estimate common background per feature.

    Parameters
    ----------
    X : (N, M) mixture data
    method : str
        "minimum" : min across samples
        "lower_quantile" : 10th percentile
        "robust_lower" : trimmed mean of bottom 20%
    """
    if method == "minimum":
        return X.min(axis=1)
    elif method == "lower_quantile":
        return np.percentile(X, 10, axis=1)
    elif method == "robust_lower":
        sorted_X = np.sort(X, axis=1)
        n_trim = max(1, int(X.shape[1] * 0.2))
        return sorted_X[:, :n_trim].mean(axis=1)
    else:
        raise ValueError(f"Unknown method: {method}")


def subtract_background(X, background):
    """Subtract background, keeping non-negative residuals."""
    residual = X - background[:, np.newaxis]
    return np.maximum(residual, 0)


class SharedSpecificNMF:
    """NMF with explicit shared background + cell-type-specific basis.

    Model: X_d ≈ b_d @ 1^T + W_d @ H

    Two approaches:
    - "fixed_background": estimate b from data, subtract, run NMF on residual
    - "sparse_specific": L1 penalty on W to encourage sparsity
    """

    def __init__(self, n_components=4, max_iter=500, random_state=42,
                 normalize_h=True, normalize_bands=True,
                 background_method="minimum", l1_penalty=0.0):
        self.n_components = n_components
        self.max_iter = max_iter
        self.random_state = random_state
        self.normalize_h = normalize_h
        self.normalize_bands = normalize_bands
        self.background_method = background_method
        self.l1_penalty = l1_penalty
        self.W_bands_ = None
        self.H_ = None
        self.background_ = None
        self.band_indices_ = None
        self.errors_ = []

    def fit(self, X, distances, verbose=False):
        N, M = X.shape
        K = self.n_components
        eps = 1e-10

        if self.background_method != "none":
            bg = estimate_background(X, distances, self.background_method)
            X_residual = subtract_background(X, bg)
            self.background_ = bg
        else:
            X_residual = X.copy()
            self.background_ = np.zeros(N)

        band_indices = _group_by_distance(distances)

        if self.normalize_bands:
            X_bands = _normalize_bands(X_residual, band_indices)
        else:
            X_bands = {d: X_residual[idx].copy() for d, idx in band_indices.items()}

        rng = np.random.RandomState(self.random_state)
        H = rng.rand(K, M).astype(np.float64) + eps
        W_bands = {}
        for d in sorted(band_indices.keys()):
            n_d = len(band_indices[d])
            W_bands[d] = rng.rand(n_d, K).astype(np.float64) + eps

        if self.normalize_h:
            _normalize_h_inplace(H)

        self.errors_ = []
        for it in range(self.max_iter):
            HHt = H @ H.T
            for d in band_indices:
                Wd = W_bands[d]
                num = X_bands[d] @ H.T
                den = Wd @ HHt + self.l1_penalty + eps
                Wd *= num / den
                W_bands[d] = Wd

            num = np.zeros_like(H)
            den = np.zeros((K, K))
            for d in band_indices:
                Wd = W_bands[d]
                num += Wd.T @ X_bands[d]
                den += Wd.T @ Wd
            H *= num / (den @ H + eps)

            if self.normalize_h:
                _normalize_h_inplace(H)

            if (it + 1) % 50 == 0 or it == 0 or it == self.max_iter - 1:
                err = sum(
                    np.sum((X_bands[d] - W_bands[d] @ H) ** 2)
                    for d in band_indices
                )
                self.errors_.append((it + 1, np.sqrt(err)))
                if verbose:
                    print(f"  iter {it+1}: err = {np.sqrt(err):.6f}", flush=True)

        self.W_bands_ = W_bands
        self.H_ = H
        self.band_indices_ = band_indices
        self.n_features_ = N
        return self

    def get_W_full(self):
        W = np.zeros((self.n_features_, self.n_components))
        for d, idx in self.band_indices_.items():
            W[idx] = self.W_bands_[d]
        return W

    def get_H_normalized(self):
        cs = self.H_.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return self.H_ / cs


class OverlapPenaltyNMF:
    """NMF with overlap penalty between components.

    Penalizes: sum_d sum_{k<l} W_d[:,k]^T @ W_d[:,l]
    """

    def __init__(self, n_components=4, max_iter=500, random_state=42,
                 normalize_h=True, normalize_bands=True,
                 overlap_penalty=0.01):
        self.n_components = n_components
        self.max_iter = max_iter
        self.random_state = random_state
        self.normalize_h = normalize_h
        self.normalize_bands = normalize_bands
        self.overlap_penalty = overlap_penalty
        self.W_bands_ = None
        self.H_ = None
        self.band_indices_ = None
        self.errors_ = []

    def fit(self, X, distances, verbose=False):
        N, M = X.shape
        K = self.n_components
        eps = 1e-10

        band_indices = _group_by_distance(distances)
        if self.normalize_bands:
            X_bands = _normalize_bands(X, band_indices)
        else:
            X_bands = {d: X[idx].copy() for d, idx in band_indices.items()}

        rng = np.random.RandomState(self.random_state)
        H = rng.rand(K, M).astype(np.float64) + eps
        W_bands = {}
        for d in sorted(band_indices.keys()):
            n_d = len(band_indices[d])
            W_bands[d] = rng.rand(n_d, K).astype(np.float64) + eps

        if self.normalize_h:
            _normalize_h_inplace(H)

        lam = self.overlap_penalty
        for it in range(self.max_iter):
            HHt = H @ H.T
            for d in band_indices:
                Wd = W_bands[d]
                num = X_bands[d] @ H.T
                # Overlap penalty gradient: for component k, sum_{l!=k} W[:,l]
                overlap_grad = np.zeros_like(Wd)
                for k in range(K):
                    for l in range(K):
                        if l != k:
                            overlap_grad[:, k] += Wd[:, l]
                den = Wd @ HHt + lam * overlap_grad + eps
                Wd *= num / den
                W_bands[d] = Wd

            num = np.zeros_like(H)
            den = np.zeros((K, K))
            for d in band_indices:
                Wd = W_bands[d]
                num += Wd.T @ X_bands[d]
                den += Wd.T @ Wd
            H *= num / (den @ H + eps)

            if self.normalize_h:
                _normalize_h_inplace(H)

            if (it + 1) % 50 == 0 or it == 0 or it == self.max_iter - 1:
                err = sum(
                    np.sum((X_bands[d] - W_bands[d] @ H) ** 2)
                    for d in band_indices
                )
                self.errors_.append((it + 1, np.sqrt(err)))

        self.W_bands_ = W_bands
        self.H_ = H
        self.band_indices_ = band_indices
        self.n_features_ = N
        return self

    def get_W_full(self):
        W = np.zeros((self.n_features_, self.n_components))
        for d, idx in self.band_indices_.items():
            W[idx] = self.W_bands_[d]
        return W

    def get_H_normalized(self):
        cs = self.H_.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return self.H_ / cs


def _group_by_distance(distances):
    band_indices = {}
    for d in range(distances.max() + 1):
        idx = np.where(distances == d)[0]
        if len(idx) > 0:
            band_indices[d] = idx
    return band_indices


def _normalize_bands(X, band_indices):
    X_bands = {}
    for d, idx in band_indices.items():
        Xd = X[idx].copy()
        cs = Xd.sum(axis=0)
        cs[cs == 0] = 1.0
        X_bands[d] = Xd / cs[np.newaxis, :]
    return X_bands


def _normalize_h_inplace(H):
    cs = H.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    H /= cs
