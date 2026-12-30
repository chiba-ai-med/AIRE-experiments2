"""Adaptive distance-band weighting for multiband NMF."""
import numpy as np


def compute_band_weights(X, distances, method="uniform", K=None, **kwargs):
    """Compute per-band weights.

    Parameters
    ----------
    X : (N, M) mixture data
    distances : (N,) distance indices
    method : str
    K : int, number of components (needed for some methods)

    Returns
    -------
    weights : dict mapping distance -> weight
    """
    unique_d = np.unique(distances)
    if method == "uniform":
        return {int(d): 1.0 for d in unique_d}

    elif method == "coverage":
        gamma = kwargs.get("gamma", 0.5)
        total_counts = {}
        for d in unique_d:
            idx = distances == d
            total_counts[int(d)] = float(X[idx].sum())
        max_c = max(total_counts.values()) if total_counts else 1.0
        return {d: (c / max_c) ** gamma for d, c in total_counts.items()}

    elif method == "variability":
        weights = {}
        for d in unique_d:
            idx = distances == d
            Xd = X[idx]
            if Xd.shape[0] < 2:
                weights[int(d)] = 0.0
                continue
            mean_d = Xd.mean(axis=1, keepdims=True)
            mean_d[mean_d == 0] = 1e-10
            cv = np.std(Xd, axis=1) / mean_d.ravel()
            weights[int(d)] = float(np.median(cv))
        max_w = max(weights.values()) if weights else 1.0
        if max_w > 0:
            weights = {d: w / max_w for d, w in weights.items()}
        return weights

    elif method == "lowrank_signal":
        if K is None:
            raise ValueError("K required for lowrank_signal")
        weights = {}
        for d in unique_d:
            idx = distances == d
            Xd = X[idx]
            if Xd.shape[0] < K or Xd.shape[1] < K:
                weights[int(d)] = 0.0
                continue
            mean_centered = Xd - Xd.mean(axis=1, keepdims=True)
            try:
                s = np.linalg.svd(mean_centered, compute_uv=False)
                total_var = np.sum(s ** 2)
                if total_var > 0:
                    signal_var = np.sum(s[:K-1] ** 2)
                    weights[int(d)] = float(signal_var / total_var)
                else:
                    weights[int(d)] = 0.0
            except np.linalg.LinAlgError:
                weights[int(d)] = 0.0
        return weights

    elif method == "consensus":
        from .beta_nmf import BetaMultibandNMF, _group_by_distance
        if K is None:
            raise ValueError("K required for consensus")
        band_indices = _group_by_distance(distances)

        # Fit joint model
        joint = BetaMultibandNMF(
            n_components=K, beta=2.0, max_iter=200,
            random_state=kwargs.get("seed", 42),
            normalize_h=True, normalize_bands=True,
        )
        joint.fit(X, distances, verbose=False)
        H_joint = joint.H_

        weights = {}
        for d in sorted(band_indices.keys()):
            idx = band_indices[d]
            Xd = X[idx]
            if Xd.shape[0] < K:
                weights[d] = 0.0
                continue
            # Fit single-band model
            single = BetaMultibandNMF(
                n_components=K, beta=2.0, max_iter=200,
                random_state=kwargs.get("seed", 42),
                normalize_h=True, normalize_bands=False,
            )
            single_d = np.zeros_like(distances)
            single.fit(Xd, single_d[:Xd.shape[0]], verbose=False)
            H_single = single.H_

            from .evaluation import hungarian_match_corr
            _, corr = hungarian_match_corr(H_single, H_joint)
            weights[d] = max(0.0, float(corr))

        return weights

    else:
        raise ValueError(f"Unknown method: {method}")


class WeightedMultibandNMF:
    """Multiband NMF with per-band adaptive weights.

    L = sum_d omega_d * ||X_d - W_d H||^2_F
    """

    def __init__(self, n_components=4, max_iter=500, random_state=42,
                 normalize_h=True, normalize_bands=True,
                 band_weights=None, weight_method="uniform",
                 min_weight=0.01, max_weight=10.0):
        self.n_components = n_components
        self.max_iter = max_iter
        self.random_state = random_state
        self.normalize_h = normalize_h
        self.normalize_bands = normalize_bands
        self.band_weights = band_weights
        self.weight_method = weight_method
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.W_bands_ = None
        self.H_ = None
        self.band_indices_ = None
        self.errors_ = []

    def fit(self, X, distances, verbose=False):
        N, M = X.shape
        K = self.n_components
        eps = 1e-10

        band_indices = _group_by_distance(distances)

        if self.band_weights is None:
            self.band_weights = compute_band_weights(
                X, distances, method=self.weight_method, K=K
            )

        # Clip weights
        for d in self.band_weights:
            self.band_weights[d] = np.clip(
                self.band_weights[d], self.min_weight, self.max_weight
            )
        # Normalize weights to mean 1
        mean_w = np.mean(list(self.band_weights.values()))
        if mean_w > 0:
            self.band_weights = {d: w / mean_w for d, w in self.band_weights.items()}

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

        self.errors_ = []
        for it in range(self.max_iter):
            # W update per band (weight cancels for per-band W)
            HHt = H @ H.T
            for d in band_indices:
                Wd = W_bands[d]
                Wd *= (X_bands[d] @ H.T) / (Wd @ HHt + eps)
                W_bands[d] = Wd

            # H update with weights
            num = np.zeros_like(H)
            den = np.zeros((K, K))
            for d in band_indices:
                omega = self.band_weights.get(d, 1.0)
                Wd = W_bands[d]
                num += omega * Wd.T @ X_bands[d]
                den += omega * Wd.T @ Wd
            H *= num / (den @ H + eps)

            if self.normalize_h:
                _normalize_h_inplace(H)

            if (it + 1) % 50 == 0 or it == 0 or it == self.max_iter - 1:
                err = sum(
                    self.band_weights.get(d, 1.0) *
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
