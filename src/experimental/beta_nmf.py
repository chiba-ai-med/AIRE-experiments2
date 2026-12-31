"""β-divergence multiband NMF with shared H.

Supports β = 2.0 (Frobenius), 1.0 (KL), 1.5, and 0.5.
"""
import numpy as np


def _beta_divergence_value(X, WH, beta, eps=1e-10):
    """Compute β-divergence D_β(X || WH)."""
    WH = np.maximum(WH, eps)
    X = np.maximum(X, eps)

    if beta == 2.0:
        return 0.5 * np.sum((X - WH) ** 2)
    elif beta == 1.0:
        return np.sum(X * np.log(X / WH) - X + WH)
    elif beta == 0.0:
        return np.sum(X / WH - np.log(X / WH) - 1)
    else:
        return np.sum(
            (X ** beta + (beta - 1) * WH ** beta - beta * X * WH ** (beta - 1))
            / (beta * (beta - 1))
        )


class BetaMultibandNMF:
    """Multiband NMF with β-divergence loss and shared H.

    Parameters
    ----------
    n_components : int
    beta : float
        2.0 = Frobenius, 1.0 = KL, 0 = Itakura-Saito.
    max_iter : int
    random_state : int or None
    normalize_h : bool
    normalize_bands : bool
    tol : float
        Relative change in loss for convergence.
    """

    def __init__(self, n_components=4, beta=1.0, max_iter=500,
                 random_state=42, normalize_h=True, normalize_bands=True,
                 tol=1e-6, bandwidth=1):
        self.n_components = n_components
        self.beta = beta
        self.max_iter = max_iter
        self.random_state = random_state
        self.normalize_h = normalize_h
        self.normalize_bands = normalize_bands
        self.tol = tol
        self.bandwidth = bandwidth
        self.W_bands_ = None
        self.H_ = None
        self.band_indices_ = None
        self.errors_ = []

    def fit(self, X, distances, verbose=False, H_init=None, W_init=None):
        """Fit model.

        Parameters
        ----------
        X : (N, M) feature matrix
        distances : (N,) genomic distances
        H_init : (K, M) optional initial H
        W_init : (N, K) optional initial W (split into bands internally)
        """
        N, M = X.shape
        K = self.n_components
        eps = 1e-10
        beta = self.beta

        band_indices = _group_by_distance(distances, self.bandwidth)

        if self.normalize_bands:
            X_bands = _normalize_bands(X, band_indices)
        else:
            X_bands = {d: X[idx].copy() for d, idx in band_indices.items()}

        rng = np.random.RandomState(self.random_state)
        if H_init is not None:
            H = H_init.copy().astype(np.float64)
            H = np.maximum(H, eps)
        else:
            H = rng.rand(K, M).astype(np.float64) + eps
        W_bands = {}
        for d in sorted(band_indices.keys()):
            n_d = len(band_indices[d])
            if W_init is not None:
                W_bands[d] = np.maximum(W_init[band_indices[d]].copy().astype(np.float64), eps)
            else:
                W_bands[d] = rng.rand(n_d, K).astype(np.float64) + eps

        if self.normalize_h:
            _normalize_h_inplace(H)

        self.errors_ = []
        prev_loss = None

        for it in range(self.max_iter):
            if beta == 2.0:
                self._update_frobenius(X_bands, W_bands, H, band_indices, eps)
            elif beta == 1.0:
                self._update_kl(X_bands, W_bands, H, band_indices, eps)
            else:
                self._update_beta(X_bands, W_bands, H, band_indices, beta, eps)

            if self.normalize_h:
                _normalize_h_inplace(H)

            if (it + 1) % 50 == 0 or it == 0 or it == self.max_iter - 1:
                loss = sum(
                    _beta_divergence_value(X_bands[d], W_bands[d] @ H, beta)
                    for d in band_indices
                )
                self.errors_.append((it + 1, loss))
                if verbose:
                    print(f"  iter {it+1}: loss = {loss:.6f}", flush=True)

                if prev_loss is not None:
                    rel_change = abs(prev_loss - loss) / (abs(prev_loss) + eps)
                else:
                    rel_change = 1.0
                if rel_change < self.tol and it > 10:
                    if verbose:
                        print(f"  Converged at iter {it+1}")
                    break
                prev_loss = loss

        self.W_bands_ = W_bands
        self.H_ = H
        self.band_indices_ = band_indices
        self.n_features_ = N
        return self

    def _update_frobenius(self, X_bands, W_bands, H, band_indices, eps):
        HHt = H @ H.T
        for d in band_indices:
            Wd = W_bands[d]
            Wd *= (X_bands[d] @ H.T) / (Wd @ HHt + eps)
            W_bands[d] = Wd

        num = np.zeros_like(H)
        den = np.zeros((H.shape[0], H.shape[0]))
        for d in band_indices:
            Wd = W_bands[d]
            num += Wd.T @ X_bands[d]
            den += Wd.T @ Wd
        H *= num / (den @ H + eps)

    def _update_kl(self, X_bands, W_bands, H, band_indices, eps):
        K, M = H.shape
        for d in band_indices:
            Xd = X_bands[d]
            Wd = W_bands[d]
            WdH = Wd @ H + eps
            ratio = Xd / WdH  # (n_d, M)
            num = ratio @ H.T  # (n_d, K)
            den = np.ones_like(Xd) @ H.T  # (n_d, K) = sum over M of H.T
            Wd *= num / (den + eps)
            W_bands[d] = Wd

        num_H = np.zeros_like(H)
        den_H = np.zeros_like(H)
        for d in band_indices:
            Wd = W_bands[d]
            WdH = Wd @ H + eps
            ratio = X_bands[d] / WdH
            num_H += Wd.T @ ratio
            den_H += Wd.T @ np.ones_like(ratio)
        H *= num_H / (den_H + eps)

    def _update_beta(self, X_bands, W_bands, H, band_indices, beta, eps):
        K, M = H.shape
        for d in band_indices:
            Xd = X_bands[d]
            Wd = W_bands[d]
            WdH = Wd @ H + eps
            num = (Xd * WdH ** (beta - 2)) @ H.T
            den = (WdH ** (beta - 1)) @ H.T
            Wd *= num / (den + eps)
            W_bands[d] = Wd

        num_H = np.zeros_like(H)
        den_H = np.zeros_like(H)
        for d in band_indices:
            Wd = W_bands[d]
            WdH = Wd @ H + eps
            num_H += Wd.T @ (X_bands[d] * WdH ** (beta - 2))
            den_H += Wd.T @ (WdH ** (beta - 1))
        H *= num_H / (den_H + eps)

    def get_W_full(self):
        W = np.zeros((self.n_features_, self.n_components))
        for d, idx in self.band_indices_.items():
            W[idx] = self.W_bands_[d]
        return W

    def get_H_normalized(self):
        cs = self.H_.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return self.H_ / cs


def _group_by_distance(distances, bandwidth=1):
    if bandwidth <= 1:
        band_indices = {}
        for d in range(distances.max() + 1):
            idx = np.where(distances == d)[0]
            if len(idx) > 0:
                band_indices[d] = idx
        return band_indices
    d_max = distances.max()
    band_indices = {}
    b = 0
    while b * bandwidth <= d_max:
        lo = b * bandwidth
        hi = lo + bandwidth
        idx = np.where((distances >= lo) & (distances < hi))[0]
        if len(idx) > 0:
            band_indices[b] = idx
        b += 1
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
