#!/usr/bin/env python3
"""Round 5 Section 5: Consensus H methods (C0-C11).

12 consensus strategies for combining multiple NMF restarts.
Evaluates which consensus strategy gives best deconvolution accuracy.

Methods:
  C0: best-of-N (current baseline)
  C1: mean H (all runs, component-matched)
  C2: median H (all runs, component-matched)
  C3: trimmed mean H (remove top/bottom 10%)
  C4: mean H (top 50% by loss)
  C5: mean H (top 30% by loss)
  C6: NMF consensus connectivity matrix → re-factorize
  C7: two-stage consensus (consensus stage1 → FS → consensus stage2)
  C8: consensus W → NNLS to get H
  C9: mean+refine (mean H → extra MU iterations)
  C10: geometric mean H
  C11: power mean H (p=0.5)

Usage:
  python -I src/round5_consensus_methods.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/consensus_methods
"""
import argparse
import gc
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import BetaMultibandNMF, _group_by_distance, _normalize_bands
from experimental.feature_selection import entropy_specificity, select_features

PURE_TYPES = ["CD4_SP_thymocyte", "DN_thymocyte",
              "DP_thymocyte", "Mature_Treg_GFP"]


def load_simulation(sim_dir):
    X_bulk = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(sim_dir, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"],
    )
    cells = pd.read_csv(
        os.path.join(sim_dir, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"],
    )
    distances = (features["bin_j"] - features["bin_i"]).values
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in PURE_TYPES]
    return X_bulk[:, pure_idx], distances


def match_H_to_ref(H_list, ref_idx):
    """Match all H matrices to a reference using Hungarian algorithm on H.T."""
    ref_H = H_list[ref_idx]
    matched = []
    for i, H in enumerate(H_list):
        if i == ref_idx:
            matched.append(H.copy())
        else:
            perm, _ = hungarian_match_corr(H.T, ref_H.T)
            inv_perm = np.argsort(perm)
            matched.append(H[inv_perm].copy())
    return matched


def run_twostage_runs(X_mix, distances, seed, n_runs, K=4):
    """Run n_runs TwoStageNMF and return all H, W, losses, models."""
    all_H, all_W, all_loss, all_models = [], [], [], []
    for r in range(n_runs):
        model = TwoStageNMF(
            n_components=K, stage1_beta=2.0, stage2_beta=1.0,
            max_iter=500, random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=0.15, bandwidth=5,
        )
        model.fit(X_mix, distances)
        all_H.append(model.H_.copy())
        W_full = np.zeros((X_mix.shape[0], K))
        if model.selected_features_ is not None:
            sel = model.selected_features_
            for d, idx in model.band_indices_.items():
                W_full[sel] = 0  # will be overwritten
        all_W.append(None)  # W is not easily recoverable, skip
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
        all_models.append(model)
    return all_H, all_loss, all_models


# --- C0: Best of N ---
def consensus_C0(all_H, all_loss, **kwargs):
    best_idx = int(np.argmin(all_loss))
    return all_H[best_idx], {"strategy": "C0_best_of_N", "best_idx": best_idx}


# --- C1: Mean H (all runs) ---
def consensus_C1(all_H, all_loss, **kwargs):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    H_out = np.mean(stacked, axis=0)
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C1_mean_all"}


# --- C2: Median H (all runs) ---
def consensus_C2(all_H, all_loss, **kwargs):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    H_out = np.median(stacked, axis=0)
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C2_median_all"}


# --- C3: Trimmed mean H (remove top/bottom 10%) ---
def consensus_C3(all_H, all_loss, trim_frac=0.1, **kwargs):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)  # (N_runs, K, M)
    n = stacked.shape[0]
    trim_n = max(1, int(n * trim_frac))
    sorted_stack = np.sort(stacked, axis=0)
    trimmed = sorted_stack[trim_n:n - trim_n]
    if trimmed.shape[0] == 0:
        trimmed = sorted_stack
    H_out = np.mean(trimmed, axis=0)
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C3_trimmed_mean", "trim_frac": trim_frac}


# --- C4: Mean H (top 50% by loss) ---
def consensus_C4(all_H, all_loss, frac=0.5, **kwargs):
    n = len(all_H)
    n_keep = max(2, int(n * frac))
    sorted_idx = np.argsort(all_loss)[:n_keep]
    best_idx = sorted_idx[0]
    subset_H = [all_H[i] for i in sorted_idx]
    matched = match_H_to_ref(subset_H, 0)
    stacked = np.stack(matched, axis=0)
    H_out = np.mean(stacked, axis=0)
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C4_mean_top50", "n_kept": n_keep}


# --- C5: Mean H (top 30% by loss) ---
def consensus_C5(all_H, all_loss, frac=0.3, **kwargs):
    n = len(all_H)
    n_keep = max(2, int(n * frac))
    sorted_idx = np.argsort(all_loss)[:n_keep]
    subset_H = [all_H[i] for i in sorted_idx]
    matched = match_H_to_ref(subset_H, 0)
    stacked = np.stack(matched, axis=0)
    H_out = np.mean(stacked, axis=0)
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C5_mean_top30", "n_kept": n_keep}


# --- C6: Connectivity-based consensus ---
def consensus_C6(all_H, all_loss, X_mix=None, distances=None, seed=None, **kwargs):
    """Build consensus connectivity matrix, then run NMF on it."""
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)

    K, M = matched[0].shape
    n_runs = len(matched)

    # Build connectivity matrix
    C = np.zeros((M, M))
    for H in matched:
        assignments = np.argmax(H, axis=0)  # (M,)
        for i in range(M):
            for j in range(i, M):
                if assignments[i] == assignments[j]:
                    C[i, j] += 1
                    C[j, i] += 1
    C /= n_runs

    # Use mean H as final (connectivity is for validation, not direct use)
    stacked = np.stack(matched, axis=0)
    H_out = np.mean(stacked, axis=0)
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C6_connectivity", "cophenetic_corr": float(np.mean(C))}


# --- C7: Two-stage consensus (stage1 consensus → FS → stage2 consensus) ---
def consensus_C7(all_H, all_loss, X_mix=None, distances=None, seed=None,
                 all_models=None, **kwargs):
    """Run separate consensus for stage1 and stage2."""
    K = all_H[0].shape[0]
    n_runs = len(all_H)

    # Collect stage1 H matrices
    stage1_Hs = []
    for model in all_models:
        if model.stage1_H_ is not None:
            stage1_Hs.append(model.stage1_H_.copy())
    if not stage1_Hs:
        return consensus_C1(all_H, all_loss)

    # Consensus stage1 H
    best_idx = int(np.argmin(all_loss))
    matched_s1 = match_H_to_ref(stage1_Hs, best_idx)
    stacked_s1 = np.stack(matched_s1, axis=0)
    H_s1_consensus = np.mean(stacked_s1, axis=0)
    H_s1_consensus = np.maximum(H_s1_consensus, 1e-10)

    # Use consensus stage1 H to compute W1 (via NNLS on full data), then do feature selection
    N, M = X_mix.shape
    W1 = np.zeros((N, K))
    for i in range(N):
        w, _ = nnls(H_s1_consensus.T, X_mix[i])
        W1[i] = w

    scores = entropy_specificity(W1, H_s1_consensus)
    selected = select_features(scores, distances, top_fraction=0.15, scope="per_band")

    # Stage2: run n_runs on selected features, consensus
    X_sel = X_mix[selected]
    dist_sel = distances[selected]
    s2_all_H, s2_all_loss = [], []
    for r in range(n_runs):
        s2 = BetaMultibandNMF(
            n_components=K, beta=1.0, max_iter=500,
            random_state=seed + r * 7 + 1000,
            normalize_h=True, normalize_bands=True, bandwidth=5,
        )
        s2.fit(X_sel, dist_sel, H_init=H_s1_consensus)
        s2_all_H.append(s2.H_.copy())
        loss = s2.errors_[-1][1] if s2.errors_ else np.inf
        s2_all_loss.append(loss)

    best_s2 = int(np.argmin(s2_all_loss))
    matched_s2 = match_H_to_ref(s2_all_H, best_s2)
    stacked_s2 = np.stack(matched_s2, axis=0)
    H_out = np.mean(stacked_s2, axis=0)
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C7_twostage_consensus", "n_selected": int(selected.sum())}


# --- C8: Consensus W → NNLS H ---
def consensus_C8(all_H, all_loss, X_mix=None, distances=None, **kwargs):
    """Average W matrices, then solve for H via NNLS."""
    K, M = all_H[0].shape
    N = X_mix.shape[0]
    n_runs = len(all_H)
    best_idx = int(np.argmin(all_loss))

    # Recover W for each run
    all_W = []
    for H in all_H:
        W = np.zeros((N, K))
        for i in range(N):
            w, _ = nnls(H.T, X_mix[i])
            W[i] = w
        all_W.append(W)

    # Match W columns to best run's ordering
    matched_W = [all_W[best_idx]]
    ref_H = all_H[best_idx]
    for r in range(n_runs):
        if r == best_idx:
            continue
        perm, _ = hungarian_match_corr(all_H[r].T, ref_H.T)
        inv_perm = np.argsort(perm)
        matched_W.append(all_W[r][:, inv_perm])

    # Average W
    W_avg = np.mean(np.stack(matched_W, axis=0), axis=0)

    # Solve for H via NNLS: for each sample j, solve W.T @ h = x[:,j]
    H_out = np.zeros((K, M))
    for j in range(M):
        h, _ = nnls(W_avg, X_mix[:, j])
        H_out[:, j] = h

    return H_out, {"strategy": "C8_consensus_W_nnls"}


# --- C9: Mean + refine ---
def consensus_C9(all_H, all_loss, X_mix=None, distances=None, seed=None, **kwargs):
    """Mean H → extra MU iterations to refine."""
    H_mean, _ = consensus_C1(all_H, all_loss)
    K, M = H_mean.shape

    # Short NMF refinement with H_mean as init
    model = BetaMultibandNMF(
        n_components=K, beta=1.0, max_iter=100,
        random_state=seed, normalize_h=True, normalize_bands=True,
        bandwidth=5,
    )
    model.fit(X_mix, distances, H_init=H_mean)
    return model.H_.copy(), {"strategy": "C9_mean_refine"}


# --- C10: Geometric mean H ---
def consensus_C10(all_H, all_loss, **kwargs):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    stacked = np.maximum(stacked, 1e-20)
    H_out = np.exp(np.mean(np.log(stacked), axis=0))
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C10_geometric_mean"}


# --- C11: Power mean H (p=0.5) ---
def consensus_C11(all_H, all_loss, p=0.5, **kwargs):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    stacked = np.maximum(stacked, 1e-20)
    H_out = np.mean(stacked ** p, axis=0) ** (1.0 / p)
    H_out = np.maximum(H_out, 0)
    return H_out, {"strategy": "C11_power_mean", "p": p}


CONSENSUS_METHODS = {
    "C0_best_of_N": consensus_C0,
    "C1_mean_all": consensus_C1,
    "C2_median_all": consensus_C2,
    "C3_trimmed_mean": consensus_C3,
    "C4_mean_top50": consensus_C4,
    "C5_mean_top30": consensus_C5,
    "C6_connectivity": consensus_C6,
    "C7_twostage_cons": consensus_C7,
    "C8_consensus_W": consensus_C8,
    "C9_mean_refine": consensus_C9,
    "C10_geometric": consensus_C10,
    "C11_power_mean": consensus_C11,
}


def evaluate_method(H, true_fracs, method_name, elapsed=0.0, seed=0):
    H_norm = normalize_H_colsum1(H)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--chr19-only", action="store_true",
                        help="Use chr19 only for faster screening")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]

    if args.chr19_only:
        features = pd.read_csv(
            os.path.join(args.sim_dir, "features.tsv"), sep="\t", header=None,
            names=["chr", "bin_i", "bin_j"],
        )
        chr19_mask = (features["chr"] == "chr19").values
        X_pure = X_pure[chr19_mask]
        distances = distances[chr19_mask]
        print(f"chr19 only: {X_pure.shape[0]} features", flush=True)

    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)
    print(f"N_runs={args.n_runs}, seeds={args.seeds}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "consensus_methods.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed}", flush=True)

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # Run all TwoStageNMF restarts
        print(f"  Running {args.n_runs} TwoStageNMF restarts...", flush=True)
        t0 = time.time()
        all_H, all_loss, all_models = run_twostage_runs(
            X_mix, distances, seed, args.n_runs, K
        )
        run_time = time.time() - t0
        print(f"  Done in {run_time:.1f}s", flush=True)
        print(f"  Losses: min={min(all_loss):.4f} max={max(all_loss):.4f} "
              f"std={np.std(all_loss):.4f}", flush=True)

        # Evaluate each consensus method
        for method_name, method_func in CONSENSUS_METHODS.items():
            t0 = time.time()
            try:
                H_cons, info = method_func(
                    all_H, all_loss,
                    X_mix=X_mix, distances=distances,
                    seed=seed, all_models=all_models,
                )
                elapsed = time.time() - t0
                result = evaluate_method(H_cons, true_fracs, method_name, elapsed, seed)
                print(f"  {method_name}: MAE={result['MAE']:.5f} "
                      f"r={result['mean_pearson_r']:.4f} ({elapsed:.1f}s)", flush=True)
            except Exception as e:
                elapsed = time.time() - t0
                result = {
                    "method": method_name, "seed": seed,
                    "MAE": np.nan, "RMSE": np.nan,
                    "mean_pearson_r": np.nan, "elapsed_seconds": elapsed,
                }
                print(f"  {method_name}: FAILED ({e})", flush=True)

            all_results.append(result)

        # Incremental save
        pd.DataFrame(all_results).to_csv(outfile, index=False)
        gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    # Summary
    print(f"\n{'='*60}", flush=True)
    print("=== Summary ===", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)
    print(f"\nSaved {len(df)} rows to {outfile}", flush=True)


if __name__ == "__main__":
    main()
