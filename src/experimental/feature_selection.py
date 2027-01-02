"""Feature selection methods for two-stage NMF."""
import numpy as np
from scipy import stats


def entropy_specificity(W, H=None):
    """FS1: Kim & Park entropy-based specificity score.

    Score = 1 + sum(p_ik * log2(p_ik)) / log2(K)
    1 = perfectly specific, 0 = uniform.

    Parameters
    ----------
    W : (N, K) basis matrix
    H : (K, M) optional, used for scale adjustment A_ik = W_ik * mean(H_k,:)
    """
    A = _scale_adjusted_W(W, H)
    K = A.shape[1]
    eps = 1e-20
    row_sums = A.sum(axis=1, keepdims=True)
    zero_rows = (row_sums.ravel() == 0)
    row_sums[row_sums == 0] = 1.0
    P = A / row_sums
    # Kim & Park: entropy = sum(p * log2(p)), which is <= 0
    entropy = np.sum(P * np.log2(P + eps), axis=1)  # negative
    scores = 1.0 + entropy / np.log2(K)
    scores[zero_rows] = 0.0
    return np.clip(scores, 0, 1)


def max_loading_ratio(W, H=None):
    """FS2: Maximum loading ratio = max_k(A_ik) / sum_k(A_ik)."""
    A = _scale_adjusted_W(W, H)
    row_sums = A.sum(axis=1)
    row_sums[row_sums == 0] = 1.0
    return A.max(axis=1) / row_sums


def top_two_margin(W, H=None):
    """FS3: (a1 - a2) / (a1 + eps)."""
    A = _scale_adjusted_W(W, H)
    sorted_A = np.sort(A, axis=1)[:, ::-1]
    a1 = sorted_A[:, 0]
    a2 = sorted_A[:, 1] if A.shape[1] > 1 else np.zeros_like(a1)
    return (a1 - a2) / (a1 + 1e-10)


def gini_coefficient(W, H=None):
    """FS4: Gini coefficient across components for each feature."""
    A = _scale_adjusted_W(W, H)
    N, K = A.shape
    sorted_A = np.sort(A, axis=1)
    row_sums = sorted_A.sum(axis=1)
    idx = np.arange(1, K + 1)
    weighted_sums = (sorted_A * idx[np.newaxis, :]).sum(axis=1)
    gini = np.where(
        row_sums == 0,
        0.0,
        (2 * weighted_sums / (K * row_sums)) - (K + 1) / K,
    )
    return gini


def variance_based(X, distances=None, method="cv"):
    """FS5: Variance-based selection.

    Parameters
    ----------
    X : (N, M) mixture data
    method : str, "var", "cv", "fano", "overdispersion"
    """
    if method == "var":
        return np.var(X, axis=1)
    elif method == "cv":
        means = np.mean(X, axis=1)
        stds = np.std(X, axis=1)
        means[means == 0] = 1e-10
        return stds / means
    elif method == "fano":
        means = np.mean(X, axis=1)
        var = np.var(X, axis=1)
        means[means == 0] = 1e-10
        return var / means
    elif method == "overdispersion":
        means = np.mean(X, axis=1)
        var = np.var(X, axis=1)
        expected_var = means  # Poisson expectation
        expected_var[expected_var == 0] = 1e-10
        return (var - expected_var) / expected_var
    else:
        raise ValueError(f"Unknown method: {method}")


def thunder_style_selection(W, feature_scores, distances, is_inter=None):
    """FS6: THUNDER-style feature selection.

    For intra: feature_score > median + 3*MAD or score == 1
    For inter: feature_score > mean + 3*SD or score == 1 or std > mean + 3*SD

    Since our data is all intra-chromosomal, we use the intra rule.
    """
    if is_inter is None:
        is_inter = np.zeros(len(feature_scores), dtype=bool)

    selected = np.zeros(len(feature_scores), dtype=bool)

    # Intra-chromosomal
    intra = ~is_inter
    if intra.sum() > 0:
        fs_intra = feature_scores[intra]
        med = np.median(fs_intra)
        mad = 1.4826 * np.median(np.abs(fs_intra - med))
        threshold = med + 3 * mad
        intra_sel = (fs_intra > threshold) | (np.round(fs_intra, 10) == 1)
        selected[intra] = intra_sel

    # Inter-chromosomal
    if is_inter.sum() > 0:
        fs_inter = feature_scores[is_inter]
        mean_s = np.mean(fs_inter)
        std_s = np.std(fs_inter, ddof=1)
        W_inter = W[is_inter]
        std_dev = np.std(W_inter, axis=1, ddof=1)
        mean_sd = np.mean(std_dev)
        std_sd = np.std(std_dev, ddof=1)
        inter_sel = (
            (fs_inter > mean_s + 3 * std_s) |
            (np.round(fs_inter, 10) == 1) |
            (std_dev > mean_sd + 3 * std_sd)
        )
        selected[is_inter] = inter_sel

    return selected


def stability_based(X, distances, K, n_runs=5, seed=42, method="multiband",
                    normalize_bands=True, max_iter=200):
    """FS7: Stability-based selection across multiple random initializations.

    Returns per-feature stability score (how consistently they load on the same component).
    """
    from .beta_nmf import BetaMultibandNMF

    all_W = []
    all_H = []
    for run in range(n_runs):
        model = BetaMultibandNMF(
            n_components=K, beta=2.0, max_iter=max_iter,
            random_state=seed + run, normalize_h=True,
            normalize_bands=normalize_bands,
        )
        model.fit(X, distances, verbose=False)
        all_W.append(model.get_W_full())
        all_H.append(model.H_.copy())

    # Match components across runs using H correlations with run 0
    ref_H = all_H[0]
    matched_W = [all_W[0]]
    for r in range(1, n_runs):
        from .evaluation import hungarian_match_corr
        perm, _ = hungarian_match_corr(all_H[r], ref_H)
        matched_W.append(all_W[r][:, np.argsort(perm)])

    # For each feature, measure consistency of dominant component
    N, K_comp = matched_W[0].shape
    dominant_counts = np.zeros((N, K_comp))
    for Wr in matched_W:
        dominants = np.argmax(Wr, axis=1)
        for i in range(N):
            dominant_counts[i, dominants[i]] += 1

    # Stability = max count / n_runs
    stability = dominant_counts.max(axis=1) / n_runs
    return stability


def select_features(scores, distances, top_fraction=0.15,
                    scope="global", per_component_scores=None,
                    eligible_mask=None, bandwidth=1):
    """Select top features based on scores.

    Parameters
    ----------
    scores : (N,) feature scores (higher = more specific)
    distances : (N,) distance band
    top_fraction : float, fraction to keep
    scope : str
        "global" : select top fraction globally
        "per_band" : select top fraction per distance band
        "per_band_component" : per band × component selection
    per_component_scores : (N, K) for per_band_component scope
    eligible_mask : (N,) boolean, pre-filter (e.g. from filter_low_count)
    bandwidth : int, distance grouping bandwidth (must match NMF bandwidth)
    """
    N = len(scores)
    selected = np.zeros(N, dtype=bool)

    if eligible_mask is not None:
        scores = scores.copy()
        scores[~eligible_mask] = -np.inf
        n_eligible = eligible_mask.sum()
    else:
        n_eligible = N

    if scope == "global":
        n_select = max(1, int(N * top_fraction))
        if eligible_mask is not None:
            n_select = min(n_select, n_eligible)
        top_idx = np.argsort(scores)[::-1][:n_select]
        selected[top_idx] = True

    elif scope == "per_band":
        band_indices = _group_features_by_band(distances, bandwidth)
        for band_key, idx in band_indices.items():
            n_band = len(idx)
            n_select = max(1, int(n_band * top_fraction))
            if eligible_mask is not None:
                n_eligible_band = eligible_mask[idx].sum()
                n_select = min(n_select, n_eligible_band) if n_eligible_band > 0 else 0
            if n_select == 0:
                continue
            band_scores = scores[idx]
            top = np.argsort(band_scores)[::-1][:n_select]
            selected[idx[top]] = True

    elif scope == "per_band_component":
        if per_component_scores is None:
            raise ValueError("per_component_scores required for per_band_component scope")
        K = per_component_scores.shape[1]
        band_indices = _group_features_by_band(distances, bandwidth)
        for band_key, idx in band_indices.items():
            n_band = len(idx)
            n_per_comp = max(1, int(n_band * top_fraction / K))
            if eligible_mask is not None:
                n_eligible_band = eligible_mask[idx].sum()
                n_per_comp = min(n_per_comp, n_eligible_band) if n_eligible_band > 0 else 0
            if n_per_comp == 0:
                continue
            for k in range(K):
                comp_scores = per_component_scores[idx, k]
                top = np.argsort(comp_scores)[::-1][:n_per_comp]
                selected[idx[top]] = True

    return selected


def _group_features_by_band(distances, bandwidth):
    """Group feature indices by distance band, matching NMF band grouping."""
    if bandwidth <= 1:
        band_indices = {}
        for d in np.unique(distances):
            idx = np.where(distances == d)[0]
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


def filter_low_count(X, min_total=None, min_nonzero_samples=None):
    """Filter features with low total count or few nonzero samples.

    Returns boolean mask of features to KEEP.
    """
    keep = np.ones(X.shape[0], dtype=bool)
    if min_total is not None:
        keep &= X.sum(axis=1) >= min_total
    if min_nonzero_samples is not None:
        keep &= (X > 0).sum(axis=1) >= min_nonzero_samples
    return keep


def _scale_adjusted_W(W, H=None):
    """Scale W by mean H contribution to make scores scale-invariant.

    A_ik = W_ik * mean_j(H_kj)
    """
    if H is None:
        return np.abs(W)
    h_mean = np.mean(np.abs(H), axis=1)  # (K,)
    return np.abs(W) * h_mean[np.newaxis, :]
