"""Consensus NMF with multiple restarts for multiband NMF."""
import numpy as np
from .beta_nmf import BetaMultibandNMF


def consensus_multiband_nmf(X, distances, n_components, n_restarts=10,
                            beta=2.0, max_iter=500, seed=42,
                            normalize_h=True, normalize_bands=True,
                            bandwidth=1, strategy="best",
                            verbose=False):
    """Run multiband NMF with multiple restarts and consensus.

    Parameters
    ----------
    strategy : str
        "best" : return restart with lowest final loss
        "median" : element-wise median of matched H matrices
        "mean" : element-wise mean of matched H matrices

    Returns
    -------
    H : (K, M) consensus H matrix
    info : dict with per-restart losses
    """
    all_H = []
    all_W = []
    all_loss = []

    for r in range(n_restarts):
        model = BetaMultibandNMF(
            n_components=n_components, beta=beta, max_iter=max_iter,
            random_state=seed + r * 7, normalize_h=normalize_h,
            normalize_bands=normalize_bands, bandwidth=bandwidth,
        )
        model.fit(X, distances, verbose=False)
        all_H.append(model.H_.copy())
        all_W.append(model.get_W_full())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
        if verbose:
            print(f"  restart {r}: loss={loss:.6f}", flush=True)

    best_idx = int(np.argmin(all_loss))

    if strategy == "best":
        H_out = all_H[best_idx]
    elif strategy in ("median", "mean"):
        from ..experiment_utils import hungarian_match_corr
        ref_H = all_H[best_idx]
        matched = [ref_H]
        for r in range(n_restarts):
            if r == best_idx:
                continue
            perm, _ = hungarian_match_corr(all_H[r].T, ref_H.T)
            inv_perm = np.argsort(perm)
            matched.append(all_H[r][inv_perm])
        stacked = np.stack(matched, axis=0)
        if strategy == "median":
            H_out = np.median(stacked, axis=0)
        else:
            H_out = np.mean(stacked, axis=0)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    info = {
        "n_restarts": n_restarts,
        "strategy": strategy,
        "best_restart": best_idx,
        "best_loss": float(all_loss[best_idx]),
        "all_losses": [float(l) for l in all_loss],
        "loss_std": float(np.std(all_loss)),
    }
    return H_out, info
