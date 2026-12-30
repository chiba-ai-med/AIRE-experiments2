"""Anchor-based mixing proportion estimation via SPA."""
import numpy as np
from scipy.optimize import nnls


def successive_projection(X, K, eps=1e-10):
    """Successive Projection Algorithm (SPA) for anchor identification.

    Finds K extreme points (anchor features) in the row-normalized feature space.

    Parameters
    ----------
    X : (N, M) feature matrix (features × samples)
    K : int, number of anchors to find

    Returns
    -------
    anchor_indices : (K,) indices of anchor features
    """
    N, M = X.shape
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_norm = X / row_sums  # L1-normalized rows

    residual = X_norm.copy()
    anchors = []

    for k in range(K):
        norms = np.sum(residual ** 2, axis=1)
        idx = np.argmax(norms)
        anchors.append(idx)

        u = residual[idx].copy()
        u_norm = np.dot(u, u)
        if u_norm < eps:
            break
        proj = residual @ u / u_norm
        residual = residual - np.outer(proj, u)

    return np.array(anchors)


def spa_with_svd_denoising(X, K, eps=1e-10):
    """SPA on SVD-denoised feature profiles.

    Projects features to the top-K subspace before anchor search.
    """
    N, M = X.shape
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_norm = X / row_sums

    if M <= K:
        return successive_projection(X, K, eps)

    # SVD of X_norm.T (M x N) is expensive; use X_norm @ X_norm.T approach
    # Actually for N >> M, use the smaller covariance
    XtX = X_norm @ X_norm.T  # would be N x N — too big
    # Instead: project via right singular vectors of X_norm
    # X_norm = U S V^T, V is M x K
    # Use economy SVD: X_norm^T is M x N
    U, s, Vt = np.linalg.svd(X_norm.T, full_matrices=False)
    # U: M x min(M,N), s: min(M,N), Vt: min(M,N) x N
    # Keep top K components
    V_k = Vt[:K].T  # (N, K) - feature coordinates in K-dim space
    S_k = np.diag(s[:K])
    X_projected = V_k @ S_k  # (N, K) denoised coordinates

    return successive_projection(
        np.maximum(X_projected, 0), min(K, X_projected.shape[1]), eps
    )


def robust_spa(X, K, n_neighbors=10, eps=1e-10):
    """Robust SPA: average neighbors around each anchor.

    Parameters
    ----------
    n_neighbors : int, number of nearest neighbors to aggregate per anchor
    """
    anchors = successive_projection(X, K, eps)
    N, M = X.shape
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_norm = X / row_sums

    anchor_profiles = np.zeros((K, M))
    for k, a_idx in enumerate(anchors):
        ref = X_norm[a_idx]
        dists = np.sum((X_norm - ref[np.newaxis, :]) ** 2, axis=1)
        neighbor_idx = np.argsort(dists)[:n_neighbors]
        weights = X.sum(axis=1)[neighbor_idx]
        weights[weights == 0] = 1e-10
        weighted_profiles = X_norm[neighbor_idx] * weights[:, np.newaxis]
        anchor_profiles[k] = weighted_profiles.sum(axis=0) / weights.sum()

    return anchors, anchor_profiles


def distance_aware_anchors(X, distances, K, n_neighbors=10, eps=1e-10):
    """Find anchors per distance band and integrate.

    Parameters
    ----------
    X : (N, M)
    distances : (N,)
    K : int

    Returns
    -------
    anchor_profiles : (K, M) integrated anchor profiles
    """
    unique_d = np.unique(distances)
    all_profiles = []

    for d in unique_d:
        mask = distances == d
        Xd = X[mask]
        if Xd.shape[0] < K:
            continue
        try:
            _, profiles = robust_spa(Xd, K, n_neighbors=min(n_neighbors, Xd.shape[0]), eps=eps)
            all_profiles.append(profiles)
        except Exception:
            continue

    if not all_profiles:
        _, profiles = robust_spa(X, K, n_neighbors=n_neighbors, eps=eps)
        return profiles

    # Match profiles across bands using correlation
    ref = all_profiles[0]
    aligned = [ref]
    for profiles in all_profiles[1:]:
        from .evaluation import hungarian_match_corr
        perm, _ = hungarian_match_corr(profiles, ref)
        aligned.append(profiles[np.argsort(perm)])

    return np.mean(aligned, axis=0)


def estimate_H_from_anchors(anchor_profiles, constraint="simplex"):
    """Estimate H scale from anchor profiles with sum-to-1 constraint.

    Given A (K, M) anchor profiles, solve:
    minimize ||A^T c - 1||^2  s.t. c >= 0
    Then H = diag(c) @ A

    Parameters
    ----------
    anchor_profiles : (K, M)
    """
    K, M = anchor_profiles.shape
    ones = np.ones(M)

    c, residual = nnls(anchor_profiles.T, ones)

    if np.sum(c) < 1e-10:
        return anchor_profiles / (anchor_profiles.sum(axis=0, keepdims=True) + 1e-10), {
            "success": False, "residual": float(residual), "c": c.tolist()
        }

    H = np.diag(c) @ anchor_profiles
    cs = H.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    H /= cs

    cond = np.linalg.cond(anchor_profiles.T)
    return H, {
        "success": True,
        "residual": float(residual),
        "c": c.tolist(),
        "condition_number": float(cond),
        "rank": int(np.linalg.matrix_rank(anchor_profiles)),
    }


def anchor_regularized_nmf(X, distances, K, H_anchor, lambda_reg=0.1,
                           max_iter=500, random_state=42,
                           normalize_bands=True, normalize_h=True):
    """NMF with anchor-based H regularization.

    L = ||X - WH||^2_F + lambda * ||H - H_anchor||^2_F
    """
    from .beta_nmf import _group_by_distance, _normalize_bands, _normalize_h_inplace

    N, M = X.shape
    eps = 1e-10

    band_indices = _group_by_distance(distances)
    if normalize_bands:
        X_bands = _normalize_bands(X, band_indices)
    else:
        X_bands = {d: X[idx].copy() for d, idx in band_indices.items()}

    rng = np.random.RandomState(random_state)
    H = H_anchor.copy() + rng.rand(K, M) * 0.01
    W_bands = {}
    for d in sorted(band_indices.keys()):
        n_d = len(band_indices[d])
        W_bands[d] = rng.rand(n_d, K).astype(np.float64) + eps

    if normalize_h:
        _normalize_h_inplace(H)

    for it in range(max_iter):
        HHt = H @ H.T
        for d in band_indices:
            Wd = W_bands[d]
            Wd *= (X_bands[d] @ H.T) / (Wd @ HHt + eps)
            W_bands[d] = Wd

        num = np.zeros_like(H)
        den = np.zeros((K, K))
        for d in band_indices:
            Wd = W_bands[d]
            num += Wd.T @ X_bands[d]
            den += Wd.T @ Wd
        num += lambda_reg * H_anchor
        den_H = den @ H + lambda_reg * H
        H *= num / (den_H + eps)

        if normalize_h:
            _normalize_h_inplace(H)

    return W_bands, H, band_indices
