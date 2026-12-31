"""Python reimplementation of THUNDER's key components for ablation study.

THUNDER (Rowland et al., PLoS Genetics 2022):
  Stage 1: Brunet (KL-divergence) NMF on all features
  Feature selection: featureScore (Kim & Park entropy) + std_dev criteria
  Stage 2: Brunet NMF on selected features

We use sklearn's NMF(solver='mu', beta_loss='kullback-leibler') as the
Brunet NMF equivalent, since both use KL-divergence MU updates.
"""
import numpy as np
from sklearn.decomposition import NMF as skNMF


def thunder_feature_score(W):
    """Kim & Park feature specificity score.

    score_i = 1 + sum_k(p_ik * log2(p_ik)) / log2(K)

    Parameters
    ----------
    W : (N, K) basis matrix

    Returns
    -------
    scores : (N,) values in [0, 1], 1 = perfectly specific
    """
    W_abs = np.abs(W)
    K = W_abs.shape[1]
    eps = 1e-20
    row_sums = W_abs.sum(axis=1, keepdims=True)
    zero_rows = (row_sums.ravel() == 0)
    row_sums[row_sums == 0] = 1.0
    P = W_abs / row_sums
    entropy = np.sum(P * np.log2(P + eps), axis=1)
    scores = 1.0 + entropy / np.log2(K)
    scores[zero_rows] = 0.0
    return np.clip(scores, 0.0, 1.0)


def thunder_select_features(W, is_intra, feature_scores=None):
    """THUNDER-style feature selection.

    For intra: score > median + 3*MAD  or  score == 1
    For inter: score > mean + 3*SD  or  score == 1  or  std_dev > mean + 3*SD

    Parameters
    ----------
    W : (N, K) basis matrix from stage 1
    is_intra : (N,) boolean mask

    Returns
    -------
    selected : (N,) boolean mask
    """
    if feature_scores is None:
        feature_scores = thunder_feature_score(W)

    N = len(feature_scores)
    selected = np.zeros(N, dtype=bool)

    # Intra-chromosomal
    intra_mask = is_intra
    if intra_mask.sum() > 0:
        fs_intra = feature_scores[intra_mask]
        med = np.median(fs_intra)
        mad = 1.4826 * np.median(np.abs(fs_intra - med))
        threshold = med + 3 * mad
        intra_sel = (fs_intra > threshold) | (np.round(fs_intra, 10) == 1.0)
        selected[intra_mask] = intra_sel

    # Inter-chromosomal
    inter_mask = ~is_intra
    if inter_mask.sum() > 0:
        fs_inter = feature_scores[inter_mask]
        W_inter = W[inter_mask]
        std_dev = np.std(W_inter, axis=1, ddof=1)

        mean_s = np.mean(fs_inter)
        std_s = np.std(fs_inter, ddof=1)
        mean_sd = np.mean(std_dev)
        std_sd = np.std(std_dev, ddof=1)

        inter_sel = (
            (fs_inter > mean_s + 3 * std_s) |
            (np.round(fs_inter, 10) == 1.0) |
            (std_dev > mean_sd + 3 * std_sd)
        )
        selected[inter_mask] = inter_sel

    return selected


def run_thunder_python(X, K, is_intra=None, nrun=1, seed=42, max_iter=500):
    """Full THUNDER pipeline in Python.

    Parameters
    ----------
    X : (N, M) non-negative input matrix
    K : int, rank
    is_intra : (N,) boolean, True=intra-chromosomal. If None, all intra.
    nrun : int, number of random restarts (best selected by min loss)
    seed : int

    Returns
    -------
    H : (K, M) mixing coefficients (column-normalized)
    W : (N_sel, K) basis for selected features
    selected : (N,) boolean mask of selected features
    info : dict with stage1/stage2 details
    """
    if is_intra is None:
        is_intra = np.ones(X.shape[0], dtype=bool)

    X_nn = np.maximum(X, 0)
    nonzero = X_nn.sum(axis=1) > 0
    X_work = X_nn[nonzero]
    is_intra_work = is_intra[nonzero]

    # Stage 1: Brunet NMF (KL divergence)
    best_err = np.inf
    best_W1, best_H1 = None, None
    for run in range(nrun):
        model1 = skNMF(
            n_components=K, init="random", random_state=seed + run,
            max_iter=max_iter, solver="mu", beta_loss="kullback-leibler",
        )
        W1 = model1.fit_transform(X_work)
        H1 = model1.components_
        if model1.reconstruction_err_ < best_err:
            best_err = model1.reconstruction_err_
            best_W1 = W1
            best_H1 = H1

    # Feature selection
    feature_scores = thunder_feature_score(best_W1)
    selected_work = thunder_select_features(best_W1, is_intra_work, feature_scores)

    n_selected = selected_work.sum()
    if n_selected == 0:
        # Fallback: use stage 1 results
        H_norm = best_H1 / best_H1.sum(axis=0, keepdims=True)
        selected_full = np.zeros(X.shape[0], dtype=bool)
        selected_full[nonzero] = True
        return H_norm, best_W1, selected_full, {
            "stage1_err": best_err,
            "n_selected": 0,
            "fallback": True,
        }

    X_sel = X_work[selected_work]

    # Stage 2: Brunet NMF on selected features
    best_err2 = np.inf
    best_W2, best_H2 = None, None
    for run in range(nrun):
        model2 = skNMF(
            n_components=K, init="random", random_state=seed + run + 100,
            max_iter=max_iter, solver="mu", beta_loss="kullback-leibler",
        )
        W2 = model2.fit_transform(X_sel)
        H2 = model2.components_
        if model2.reconstruction_err_ < best_err2:
            best_err2 = model2.reconstruction_err_
            best_W2 = W2
            best_H2 = H2

    H_norm = best_H2 / best_H2.sum(axis=0, keepdims=True)

    # Map selected back to full feature space
    selected_full = np.zeros(X.shape[0], dtype=bool)
    nonzero_idx = np.where(nonzero)[0]
    selected_full[nonzero_idx[selected_work]] = True

    return H_norm, best_W2, selected_full, {
        "stage1_err": float(best_err),
        "stage2_err": float(best_err2),
        "n_selected": int(n_selected),
        "n_nonzero": int(nonzero.sum()),
        "feature_score_mean": float(feature_scores.mean()),
        "feature_score_std": float(feature_scores.std()),
        "fallback": False,
    }


def run_thunder_stage1_only(X, K, nrun=1, seed=42, max_iter=500):
    """Stage 1 only: Brunet NMF without feature selection."""
    X_nn = np.maximum(X, 0)
    nonzero = X_nn.sum(axis=1) > 0
    X_work = X_nn[nonzero]

    best_err = np.inf
    best_W, best_H = None, None
    for run in range(nrun):
        model = skNMF(
            n_components=K, init="random", random_state=seed + run,
            max_iter=max_iter, solver="mu", beta_loss="kullback-leibler",
        )
        W = model.fit_transform(X_work)
        H = model.components_
        if model.reconstruction_err_ < best_err:
            best_err = model.reconstruction_err_
            best_W = W
            best_H = H

    H_norm = best_H / best_H.sum(axis=0, keepdims=True)
    return H_norm, best_W
