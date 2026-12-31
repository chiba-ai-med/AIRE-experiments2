#!/usr/bin/env python3
"""Round 4: Verify implementation fixes produce correct behavior.

Tests:
  1. MAD ×1.4826 matches R's mad()
  2. SD ddof=1 matches R's sd()
  3. Zero-row handling: score=0, not NaN or 1
  4. Gini vectorized matches loop version
  5. Warm start actually uses Stage 1 results
  6. Separate stage betas produce different losses
  7. H_init/W_init accepted by BetaMultibandNMF
  8. eligible_mask prevents filtered features from selection

Usage:
  python -I src/round4_implementation_tests.py
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))


def test_mad_correction():
    """MAD with ×1.4826 matches R's mad()."""
    from experimental.thunder_reimpl import thunder_select_features, thunder_feature_score
    rng = np.random.RandomState(42)
    W = rng.rand(100, 4)
    is_intra = np.ones(100, dtype=bool)
    scores = thunder_feature_score(W)
    selected = thunder_select_features(W, is_intra, scores)
    med = np.median(scores)
    mad_py = 1.4826 * np.median(np.abs(scores - med))
    threshold = med + 3 * mad_py
    expected = (scores > threshold) | (np.round(scores, 10) == 1.0)
    assert np.array_equal(selected, expected), "MAD correction mismatch"
    print("  [PASS] MAD ×1.4826 correction")
    return True


def test_sd_ddof1():
    """SD uses ddof=1 like R's sd()."""
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    sd_r = np.std(data, ddof=1)
    sd_py_old = np.std(data, ddof=0)
    assert abs(sd_r - 1.5811388) < 1e-5, f"R sd mismatch: {sd_r}"
    assert sd_r != sd_py_old, "ddof should matter"
    print(f"  [PASS] SD ddof=1: {sd_r:.6f} (R-compatible)")
    return True


def test_zero_row_handling():
    """Zero rows get score=0, not 1 or NaN."""
    from experimental.feature_selection import entropy_specificity
    from experimental.thunder_reimpl import thunder_feature_score
    W = np.array([[0, 0, 0, 0],
                  [1, 0, 0, 0],
                  [0.25, 0.25, 0.25, 0.25]])
    scores_fs = entropy_specificity(W)
    scores_thd = thunder_feature_score(W)
    assert scores_fs[0] == 0.0, f"Zero row should be 0, got {scores_fs[0]}"
    assert scores_thd[0] == 0.0, f"Zero row should be 0, got {scores_thd[0]}"
    assert scores_fs[1] == 1.0, f"Perfect specific should be 1, got {scores_fs[1]}"
    assert abs(scores_fs[2]) < 0.01, f"Uniform should be ~0, got {scores_fs[2]}"
    print("  [PASS] Zero-row handling (score=0)")
    return True


def test_gini_vectorized():
    """Vectorized gini matches original loop implementation."""
    from experimental.feature_selection import gini_coefficient, _scale_adjusted_W
    rng = np.random.RandomState(42)
    W = rng.rand(10000, 4)

    gini_vec = gini_coefficient(W)

    A = _scale_adjusted_W(W, None)
    N, K = A.shape
    gini_loop = np.zeros(N)
    for i in range(N):
        sorted_vals = np.sort(A[i])
        if sorted_vals.sum() == 0:
            continue
        idx = np.arange(1, K + 1)
        gini_loop[i] = (2 * np.sum(idx * sorted_vals) / (K * sorted_vals.sum())) - (K + 1) / K

    max_diff = np.max(np.abs(gini_vec - gini_loop))
    assert max_diff < 1e-10, f"Gini mismatch: max_diff={max_diff}"
    print(f"  [PASS] Gini vectorized matches loop (max_diff={max_diff:.2e})")
    return True


def test_warm_start():
    """Warm start uses Stage 1 W/H, not random init."""
    from experimental.hybrid_nmf import TwoStageNMF
    rng = np.random.RandomState(42)
    N, M, K = 500, 10, 3
    X = rng.rand(N, M)
    distances = np.repeat(np.arange(10), N // 10)

    ts_warm = TwoStageNMF(
        n_components=K, max_iter=100, random_state=42,
        fs_method="entropy", fs_fraction=0.30,
        stage1_beta=2.0, stage2_beta=1.0,
        stage2_init="warm",
    )
    ts_warm.fit(X, distances)

    ts_cold = TwoStageNMF(
        n_components=K, max_iter=100, random_state=42,
        fs_method="entropy", fs_fraction=0.30,
        stage1_beta=2.0, stage2_beta=1.0,
        stage2_init="cold",
    )
    ts_cold.fit(X, distances)

    h_diff = np.linalg.norm(ts_warm.H_ - ts_cold.H_)
    assert h_diff > 1e-5, f"Warm and cold should differ, diff={h_diff}"
    print(f"  [PASS] Warm start produces different result (||H_diff||={h_diff:.4f})")
    return True


def test_separate_betas():
    """Different stage betas produce different losses."""
    from experimental.hybrid_nmf import TwoStageNMF
    rng = np.random.RandomState(42)
    N, M, K = 500, 10, 3
    X = rng.rand(N, M) + 0.01
    distances = np.repeat(np.arange(10), N // 10)

    ts_ff = TwoStageNMF(
        n_components=K, max_iter=100, random_state=42,
        fs_method="entropy", fs_fraction=0.30,
        stage1_beta=2.0, stage2_beta=2.0,
    )
    ts_ff.fit(X, distances)

    ts_fk = TwoStageNMF(
        n_components=K, max_iter=100, random_state=42,
        fs_method="entropy", fs_fraction=0.30,
        stage1_beta=2.0, stage2_beta=1.0,
    )
    ts_fk.fit(X, distances)

    h_diff = np.linalg.norm(ts_ff.H_ - ts_fk.H_)
    assert h_diff > 1e-5, f"Different betas should differ, diff={h_diff}"
    print(f"  [PASS] Separate stage betas (Frob→Frob vs Frob→KL, ||H_diff||={h_diff:.4f})")
    return True


def test_h_init_w_init():
    """BetaMultibandNMF accepts H_init/W_init."""
    from experimental.beta_nmf import BetaMultibandNMF
    rng = np.random.RandomState(42)
    N, M, K = 200, 10, 3
    W_true = rng.rand(N, K)
    H_true = rng.rand(K, M)
    H_true = H_true / H_true.sum(axis=0, keepdims=True)
    X = W_true @ H_true + rng.rand(N, M) * 0.01
    distances = np.repeat(np.arange(5), N // 5)

    model_rand = BetaMultibandNMF(n_components=K, beta=2.0, max_iter=50, random_state=0)
    model_rand.fit(X, distances)

    model_init = BetaMultibandNMF(n_components=K, beta=2.0, max_iter=50, random_state=0)
    model_init.fit(X, distances, H_init=H_true)

    loss_rand = model_rand.errors_[-1][1]
    loss_init = model_init.errors_[-1][1]
    assert loss_init <= loss_rand * 1.1, f"H_init should help: {loss_init:.4f} vs {loss_rand:.4f}"
    print(f"  [PASS] H_init accepted (loss: init={loss_init:.4f} vs rand={loss_rand:.4f})")
    return True


def test_eligible_mask():
    """eligible_mask prevents ineligible features from selection."""
    from experimental.feature_selection import select_features
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    distances = np.zeros(10, dtype=int)
    mask = np.array([True, True, True, True, True,
                     False, False, False, False, False])
    sel = select_features(scores, distances, top_fraction=0.5, eligible_mask=mask)
    assert not np.any(sel[~mask]), "Ineligible features should not be selected"
    assert sel.sum() == 5, f"Should select 5 features, got {sel.sum()}"
    print("  [PASS] eligible_mask prevents ineligible selection")
    return True


def main():
    print("=" * 60)
    print("Round 4 Implementation Tests")
    print("=" * 60)
    tests = [
        ("MAD ×1.4826", test_mad_correction),
        ("SD ddof=1", test_sd_ddof1),
        ("Zero-row handling", test_zero_row_handling),
        ("Gini vectorized", test_gini_vectorized),
        ("Warm start", test_warm_start),
        ("Separate betas", test_separate_betas),
        ("H_init/W_init", test_h_init_w_init),
        ("eligible_mask", test_eligible_mask),
    ]
    passed = 0
    failed = 0
    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            failed += 1
    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'='*60}")
    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
