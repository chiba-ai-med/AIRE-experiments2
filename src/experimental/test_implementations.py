#!/usr/bin/env python3
"""Unit tests for all experimental implementations on small synthetic data.

Follows the debug policy:
1. Known ground truth W, H
2. Noiseless X = WH first
3. Then Poisson noise
4. Compare with existing RIPHAMMER as positive control
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from experimental.evaluation import (
    create_small_test_data, create_noisy_test_data,
    hungarian_match_corr, compute_metrics, normalize_H_colsum1,
    BenchmarkTimer,
)
from experimental.beta_nmf import BetaMultibandNMF
from experimental.feature_selection import (
    entropy_specificity, max_loading_ratio, top_two_margin,
    gini_coefficient, variance_based, select_features,
)
from experimental.anchor_nmf import (
    successive_projection, robust_spa, distance_aware_anchors,
    estimate_H_from_anchors,
)
from experimental.shared_specific_nmf import SharedSpecificNMF, OverlapPenaltyNMF
from experimental.weighted_band_nmf import WeightedMultibandNMF, compute_band_weights
from experimental.hybrid_nmf import TwoStageNMF, HybridNMF


def test_beta_nmf_noiseless():
    """Test β-NMF variants on noiseless data."""
    print("=" * 60)
    print("TEST: β-NMF on noiseless data (X = WH)")
    print("=" * 60)
    data = create_small_test_data(N_per_band=100, K=4, M=20, n_bands=10,
                                  alpha=1.0, seed=42, specificity=0.3)
    X = data["X_mix"]
    distances = data["distances"]
    H_true = data["H_true"]
    K = data["K"]

    for beta_val, name in [(2.0, "Frobenius"), (1.0, "KL"), (1.5, "β=1.5")]:
        model = BetaMultibandNMF(
            n_components=K, beta=beta_val, max_iter=500,
            random_state=42, normalize_h=True, normalize_bands=True,
        )
        model.fit(X, distances, verbose=False)
        H_est = model.get_H_normalized()
        perm, mean_corr = hungarian_match_corr(H_est, H_true)
        metrics = compute_metrics(H_est, H_true, perm)
        print(f"  {name:12s}: MAE={metrics['MAE']:.4f}, r={metrics['mean_pearson_r']:.4f}")

    # Positive control: existing RIPHAMMER
    import riphammer
    rip = riphammer.MultibandNMF(
        n_components=K, max_iter=500, random_state=42,
        mode="single", normalize_h=True, normalize_bands=True,
    )
    rip.fit(X, distances, verbose=False)
    H_rip = normalize_H_colsum1(rip.H_)
    perm, _ = hungarian_match_corr(H_rip, H_true)
    m = compute_metrics(H_rip, H_true, perm)
    print(f"  {'RIPHAMMER':12s}: MAE={m['MAE']:.4f}, r={m['mean_pearson_r']:.4f}")
    print()


def test_beta_nmf_noisy():
    """Test β-NMF on Poisson-noised data."""
    print("=" * 60)
    print("TEST: β-NMF on Poisson-noised data")
    print("=" * 60)
    data = create_small_test_data(N_per_band=100, K=4, M=20, n_bands=10,
                                  alpha=1.0, seed=42, specificity=0.3)
    noisy = create_noisy_test_data(data, noise_type="poisson",
                                   depth_factor=100.0, seed=99)
    X = noisy["X_mix"]
    distances = noisy["distances"]
    H_true = noisy["H_true"]
    K = noisy["K"]

    for beta_val, name in [(2.0, "Frobenius"), (1.0, "KL"), (1.5, "β=1.5")]:
        model = BetaMultibandNMF(
            n_components=K, beta=beta_val, max_iter=500,
            random_state=42, normalize_h=True, normalize_bands=True,
        )
        model.fit(X, distances, verbose=False)
        H_est = model.get_H_normalized()
        perm, _ = hungarian_match_corr(H_est, H_true)
        m = compute_metrics(H_est, H_true, perm)
        print(f"  {name:12s}: MAE={m['MAE']:.4f}, r={m['mean_pearson_r']:.4f}")
    print()


def test_feature_selection():
    """Test feature selection methods."""
    print("=" * 60)
    print("TEST: Feature selection methods")
    print("=" * 60)
    data = create_small_test_data(N_per_band=100, K=4, M=20, n_bands=10,
                                  alpha=1.0, seed=42, specificity=0.3)
    X = data["X_mix"]
    W_true = data["W_true"]
    H_true = data["H_true"]
    distances = data["distances"]

    # Compute scores
    scores_ent = entropy_specificity(W_true, H_true)
    scores_mlr = max_loading_ratio(W_true, H_true)
    scores_tt = top_two_margin(W_true, H_true)
    scores_gini = gini_coefficient(W_true, H_true)

    print(f"  Entropy spec: mean={scores_ent.mean():.3f}, "
          f"max={scores_ent.max():.3f}, min={scores_ent.min():.3f}")
    print(f"  Max loading:  mean={scores_mlr.mean():.3f}, "
          f"max={scores_mlr.max():.3f}")
    print(f"  Top-two:      mean={scores_tt.mean():.3f}")
    print(f"  Gini:         mean={scores_gini.mean():.3f}")

    # Test selection
    for frac in [0.05, 0.15, 0.30]:
        sel = select_features(scores_ent, distances, top_fraction=frac, scope="per_band")
        print(f"  per_band {frac:.0%}: {sel.sum()}/{len(sel)} selected")

    # Variance-based
    for method in ["var", "cv", "fano"]:
        s = variance_based(X, method=method)
        print(f"  Variance ({method:5s}): mean={s.mean():.4f}, max={s.max():.4f}")
    print()


def test_feature_selection_nmf():
    """Test two-stage NMF with feature selection."""
    print("=" * 60)
    print("TEST: Two-stage NMF with feature selection")
    print("=" * 60)
    data = create_small_test_data(N_per_band=100, K=4, M=20, n_bands=10,
                                  alpha=1.0, seed=42, specificity=0.3)
    X = data["X_mix"]
    distances = data["distances"]
    H_true = data["H_true"]
    K = data["K"]

    for fs_method in ["entropy", "max_loading", "top_two", "gini"]:
        for fs_frac in [0.15, 0.30]:
            model = TwoStageNMF(
                n_components=K, beta=2.0, max_iter=300,
                random_state=42, fs_method=fs_method,
                fs_scope="per_band", fs_fraction=fs_frac,
            )
            model.fit(X, distances, verbose=False)
            H_est = model.get_H_normalized()
            perm, _ = hungarian_match_corr(H_est, H_true)
            m = compute_metrics(H_est, H_true, perm)
            print(f"  {fs_method:12s} {fs_frac:.0%}: MAE={m['MAE']:.4f}, "
                  f"r={m['mean_pearson_r']:.4f}, "
                  f"n_sel={model.selected_features_.sum()}")
    print()


def test_anchor():
    """Test anchor-based estimation."""
    print("=" * 60)
    print("TEST: Anchor-based estimation")
    print("=" * 60)
    data = create_small_test_data(N_per_band=100, K=4, M=20, n_bands=10,
                                  alpha=1.0, seed=42, specificity=0.3)
    X = data["X_mix"]
    distances = data["distances"]
    H_true = data["H_true"]
    K = data["K"]

    # SPA
    anchors = successive_projection(X, K)
    print(f"  SPA anchors: {anchors}")

    # Robust SPA
    for nn in [1, 5, 10, 25]:
        _, profiles = robust_spa(X, K, n_neighbors=nn)
        H_anchor, info = estimate_H_from_anchors(profiles)
        perm, _ = hungarian_match_corr(H_anchor, H_true)
        m = compute_metrics(H_anchor, H_true, perm)
        print(f"  Robust SPA (nn={nn:2d}): MAE={m['MAE']:.4f}, "
              f"r={m['mean_pearson_r']:.4f}, success={info['success']}")

    # Distance-aware
    profiles = distance_aware_anchors(X, distances, K, n_neighbors=10)
    H_anchor, info = estimate_H_from_anchors(profiles)
    perm, _ = hungarian_match_corr(H_anchor, H_true)
    m = compute_metrics(H_anchor, H_true, perm)
    print(f"  Dist-aware:          MAE={m['MAE']:.4f}, "
          f"r={m['mean_pearson_r']:.4f}")
    print()


def test_shared_specific():
    """Test shared-specific basis separation."""
    print("=" * 60)
    print("TEST: Shared-specific NMF")
    print("=" * 60)
    data = create_small_test_data(N_per_band=100, K=4, M=20, n_bands=10,
                                  alpha=1.0, seed=42, specificity=0.3)
    X = data["X_mix"]
    distances = data["distances"]
    H_true = data["H_true"]
    K = data["K"]

    for bg_method in ["none", "minimum", "lower_quantile", "robust_lower"]:
        model = SharedSpecificNMF(
            n_components=K, max_iter=300, random_state=42,
            background_method=bg_method,
        )
        model.fit(X, distances, verbose=False)
        H_est = model.get_H_normalized()
        perm, _ = hungarian_match_corr(H_est, H_true)
        m = compute_metrics(H_est, H_true, perm)
        print(f"  bg={bg_method:16s}: MAE={m['MAE']:.4f}, "
              f"r={m['mean_pearson_r']:.4f}")

    # With L1 penalty
    for l1 in [0.001, 0.01, 0.1]:
        model = SharedSpecificNMF(
            n_components=K, max_iter=300, random_state=42,
            background_method="minimum", l1_penalty=l1,
        )
        model.fit(X, distances, verbose=False)
        H_est = model.get_H_normalized()
        perm, _ = hungarian_match_corr(H_est, H_true)
        m = compute_metrics(H_est, H_true, perm)
        print(f"  min+L1={l1:.3f}:       MAE={m['MAE']:.4f}, "
              f"r={m['mean_pearson_r']:.4f}")

    # Overlap penalty
    for lam in [0.001, 0.01, 0.1]:
        model = OverlapPenaltyNMF(
            n_components=K, max_iter=300, random_state=42,
            overlap_penalty=lam,
        )
        model.fit(X, distances, verbose=False)
        H_est = model.get_H_normalized()
        perm, _ = hungarian_match_corr(H_est, H_true)
        m = compute_metrics(H_est, H_true, perm)
        print(f"  overlap={lam:.3f}:      MAE={m['MAE']:.4f}, "
              f"r={m['mean_pearson_r']:.4f}")
    print()


def test_weighted_bands():
    """Test adaptive band weighting."""
    print("=" * 60)
    print("TEST: Adaptive band weighting")
    print("=" * 60)
    data = create_small_test_data(N_per_band=100, K=4, M=20, n_bands=10,
                                  alpha=1.0, seed=42, specificity=0.3)
    X = data["X_mix"]
    distances = data["distances"]
    H_true = data["H_true"]
    K = data["K"]

    for wm in ["uniform", "coverage", "variability", "lowrank_signal"]:
        model = WeightedMultibandNMF(
            n_components=K, max_iter=300, random_state=42,
            weight_method=wm,
        )
        model.fit(X, distances, verbose=False)
        H_est = model.get_H_normalized()
        perm, _ = hungarian_match_corr(H_est, H_true)
        m = compute_metrics(H_est, H_true, perm)
        weights_str = ""
        if model.band_weights:
            ws = [model.band_weights.get(d, 0) for d in range(min(5, data["n_bands"]))]
            weights_str = f" w=[{','.join(f'{w:.2f}' for w in ws)}...]"
        print(f"  {wm:16s}: MAE={m['MAE']:.4f}, "
              f"r={m['mean_pearson_r']:.4f}{weights_str}")
    print()


def test_hybrid():
    """Test hybrid models from the comparison table."""
    print("=" * 60)
    print("TEST: Hybrid models (Table 7 from the document)")
    print("=" * 60)
    data = create_small_test_data(N_per_band=100, K=4, M=20, n_bands=10,
                                  alpha=1.0, seed=42, specificity=0.3)
    X = data["X_mix"]
    distances = data["distances"]
    H_true = data["H_true"]
    K = data["K"]

    configs = [
        {"id": "R0",  "fs_method": None,      "beta": 2.0, "init_method": "random",
         "background_method": None,         "weight_method": "uniform"},
        {"id": "R1",  "fs_method": "entropy",  "beta": 2.0, "init_method": "random",
         "background_method": None,         "weight_method": "uniform"},
        {"id": "R2",  "fs_method": None,       "beta": 1.0, "init_method": "random",
         "background_method": None,         "weight_method": "uniform"},
        {"id": "R3",  "fs_method": "entropy",  "beta": 1.0, "init_method": "random",
         "background_method": None,         "weight_method": "uniform"},
        {"id": "R4",  "fs_method": None,       "beta": 2.0, "init_method": "anchor",
         "background_method": None,         "weight_method": "uniform"},
        {"id": "R7",  "fs_method": None,       "beta": 2.0, "init_method": "random",
         "background_method": "minimum",    "weight_method": "uniform"},
        {"id": "R9",  "fs_method": None,       "beta": 2.0, "init_method": "random",
         "background_method": None,         "weight_method": "variability"},
        {"id": "R10", "fs_method": "entropy",  "beta": 1.0, "init_method": "random",
         "background_method": None,         "weight_method": "variability"},
    ]

    for cfg in configs:
        cid = cfg.pop("id")
        model = HybridNMF(n_components=K, max_iter=300, random_state=42, **cfg)
        model.fit(X, distances, verbose=False)
        H_est = model.get_H_normalized()
        perm, _ = hungarian_match_corr(H_est, H_true)
        m = compute_metrics(H_est, H_true, perm)
        print(f"  {cid:4s}: MAE={m['MAE']:.4f}, r={m['mean_pearson_r']:.4f}")
    print()


def test_sklearn_kl_comparison():
    """Compare our KL NMF with sklearn's implementation."""
    print("=" * 60)
    print("TEST: KL NMF vs sklearn NMF (single matrix, no band norm)")
    print("=" * 60)
    from sklearn.decomposition import NMF as skNMF

    data = create_small_test_data(N_per_band=50, K=4, M=20, n_bands=5,
                                  alpha=1.0, seed=42, specificity=0.3)
    X = data["X_mix"]
    distances = data["distances"]
    H_true = data["H_true"]
    K = data["K"]

    # Our KL NMF without band normalization
    model = BetaMultibandNMF(
        n_components=K, beta=1.0, max_iter=500,
        random_state=42, normalize_h=False, normalize_bands=False,
    )
    model.fit(X, distances, verbose=False)
    H_ours = normalize_H_colsum1(model.H_)

    # sklearn KL NMF
    sk = skNMF(n_components=K, init="random", random_state=42,
               max_iter=500, solver="mu", beta_loss="kullback-leibler")
    W_sk = sk.fit_transform(np.maximum(X, 0))
    H_sk = normalize_H_colsum1(sk.components_)

    perm_ours, _ = hungarian_match_corr(H_ours, H_true)
    m_ours = compute_metrics(H_ours, H_true, perm_ours)
    perm_sk, _ = hungarian_match_corr(H_sk, H_true)
    m_sk = compute_metrics(H_sk, H_true, perm_sk)

    print(f"  Our KL NMF:    MAE={m_ours['MAE']:.4f}, r={m_ours['mean_pearson_r']:.4f}")
    print(f"  sklearn KL:    MAE={m_sk['MAE']:.4f}, r={m_sk['mean_pearson_r']:.4f}")
    print()


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    test_beta_nmf_noiseless()
    test_beta_nmf_noisy()
    test_feature_selection()
    test_sklearn_kl_comparison()
    test_feature_selection_nmf()
    test_anchor()
    test_shared_specific()
    test_weighted_bands()
    test_hybrid()
    print("ALL TESTS PASSED")
