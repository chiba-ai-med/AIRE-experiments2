#!/usr/bin/env python3
"""Positive control: verify NMF recovery on synthetic X = W @ H.

Uses a larger, more structured problem where NMF identifiability is expected:
- Sparse W with block structure (each component dominates a feature block)
- 1000 features, 20 samples, K=4
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))


def main():
    os.makedirs("results/statistics", exist_ok=True)
    rng = np.random.RandomState(42)

    K = 4
    N = 1000
    M = 20
    block = N // K

    W_true = rng.rand(N, K) * 0.05
    for k in range(K):
        W_true[k * block:(k + 1) * block, k] += rng.rand(block) * 0.5 + 0.5

    H_true = rng.dirichlet(np.ones(K) * 0.5, size=M).T  # (K, M)
    X = W_true @ H_true + rng.rand(N, M) * 0.001
    distances = np.tile(np.arange(50), N // 50)

    from experiment_utils import (
        hungarian_match_corr, compute_full_metrics, normalize_H_colsum1
    )

    lines = ["=== Positive Control: X = W @ H recovery ==="]
    lines.append(f"X shape: {X.shape}, K={K}, block-structured W")
    all_pass = True

    # RIPHAMMER
    import riphammer
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=2000, random_state=42,
        mode='single', normalize_h=True, normalize_bands=True,
    )
    model.fit(X, distances, verbose=False)
    H_r = model.H_
    H_r_norm = normalize_H_colsum1(H_r)
    H_true_norm = normalize_H_colsum1(H_true)
    perm_r, mc_r = hungarian_match_corr(H_r_norm.T, H_true_norm.T)
    metrics_r = compute_full_metrics(H_r_norm.T, H_true_norm.T, perm_r)
    mae_r = metrics_r['MAE']
    r_r = metrics_r['mean_pearson_r']
    lines.append(f"\nRIPHAMMER: MAE={mae_r:.6f}, r={r_r:.6f}")
    threshold = 0.05
    if mae_r > threshold:
        lines.append(f"  FAIL: MAE {mae_r:.6f} > {threshold}")
        all_pass = False
    else:
        lines.append(f"  PASS (MAE < {threshold})")

    # Standard NMF
    from sklearn.decomposition import NMF
    model_s = NMF(n_components=K, init="nndsvd", random_state=42, max_iter=2000)
    W_s = model_s.fit_transform(np.maximum(X, 0))
    H_s = model_s.components_
    H_s_norm = normalize_H_colsum1(H_s)
    perm_s, mc_s = hungarian_match_corr(H_s_norm.T, H_true_norm.T)
    metrics_s = compute_full_metrics(H_s_norm.T, H_true_norm.T, perm_s)
    mae_s = metrics_s['MAE']
    r_s = metrics_s['mean_pearson_r']
    lines.append(f"\nStdNMF: MAE={mae_s:.6f}, r={r_s:.6f}")
    if mae_s > threshold:
        lines.append(f"  FAIL: MAE {mae_s:.6f} > {threshold}")
        all_pass = False
    else:
        lines.append(f"  PASS (MAE < {threshold})")

    # Sanity: reconstruction error
    X_recon_r = model.get_W_full() @ model.H_
    X_recon_s = W_s @ H_s
    re_r = np.mean((X - X_recon_r) ** 2)
    re_s = np.mean((X - X_recon_s) ** 2)
    lines.append(f"\nReconstruction MSE: RIPHAMMER={re_r:.2e}, StdNMF={re_s:.2e}")

    verdict = "ALL PASS" if all_pass else "SOME FAILED"
    lines.append(f"\nVerdict: {verdict}")
    report = "\n".join(lines)
    print(report)
    with open("results/statistics/positive_control.txt", "w") as f:
        f.write(report + "\n")

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
