#!/usr/bin/env python3
"""Round 5 Section 5: Consensus Feature Selection.

Instead of independent FS per restart, do:
1. Run N Stage1 NMFs
2. Consensus W (component-matched average)
3. Single FS from consensus W
4. Run N Stage2 NMFs on selected features (warm-start from each restart's Stage1)
5. Consensus H (C3 trimmed mean)

Compare with standard independent-FS consensus.

Usage:
  python -I src/round5_consensus_fs.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/consensus_fs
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.beta_nmf import BetaMultibandNMF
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


def match_W_to_ref(W_list, H_list, ref_idx):
    ref_H = H_list[ref_idx]
    matched_W = []
    for i, (W, H) in enumerate(zip(W_list, H_list)):
        if i == ref_idx:
            matched_W.append(W.copy())
        else:
            perm, _ = hungarian_match_corr(H.T, ref_H.T)
            inv_perm = np.argsort(perm)
            matched_W.append(W[:, inv_perm].copy())
    return matched_W


def consensus_H_trimmed(all_H, all_loss, trim_frac=0.1):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    n = stacked.shape[0]
    trim_n = max(1, int(n * trim_frac))
    sorted_stack = np.sort(stacked, axis=0)
    trimmed = sorted_stack[trim_n:n - trim_n]
    if trimmed.shape[0] == 0:
        trimmed = sorted_stack
    return np.maximum(np.mean(trimmed, axis=0), 0)


def evaluate(H, true_fracs, method_name, elapsed, seed):
    H_norm = normalize_H_colsum1(H)
    perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
    m = compute_full_metrics(H_norm.T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }


def run_standard_consensus(X_mix, distances, seed, n_runs, K=4):
    """Standard: independent FS per restart, consensus H."""
    from experimental.hybrid_nmf import TwoStageNMF
    all_H, all_loss = [], []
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
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
    return consensus_H_trimmed(all_H, all_loss)


def run_consensus_fs(X_mix, distances, seed, n_runs, K=4,
                     fs_fraction=0.15, bandwidth=5):
    """Consensus FS: shared feature set from consensus W."""
    from experimental.beta_nmf import _group_by_distance

    # Stage 1: N independent NMFs
    all_W, all_H, all_loss = [], [], []
    for r in range(n_runs):
        model = BetaMultibandNMF(
            n_components=K, beta=2.0, max_iter=500,
            random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            bandwidth=bandwidth,
        )
        model.fit(X_mix, distances)
        W_full = model.get_W_full()
        all_W.append(W_full)
        all_H.append(model.H_.copy())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)

    # Consensus W (match components, trimmed mean)
    best_idx = int(np.argmin(all_loss))
    matched_W = match_W_to_ref(all_W, all_H, best_idx)
    stacked_W = np.stack(matched_W, axis=0)
    n = stacked_W.shape[0]
    trim_n = max(1, int(n * 0.1))
    sorted_W = np.sort(stacked_W, axis=0)
    trimmed_W = sorted_W[trim_n:n - trim_n]
    if trimmed_W.shape[0] == 0:
        trimmed_W = sorted_W
    consensus_W = np.maximum(np.mean(trimmed_W, axis=0), 0)

    # Feature selection from consensus W
    scores = entropy_specificity(consensus_W)
    selected = select_features(scores, distances, top_fraction=fs_fraction,
                               scope="per_band")

    X_sel = X_mix[selected]
    d_sel = distances[selected]

    # Stage 2: N NMFs on selected features with KL
    all_H2, all_loss2 = [], []
    for r in range(n_runs):
        model2 = BetaMultibandNMF(
            n_components=K, beta=1.0, max_iter=500,
            random_state=seed + r * 7 + 1000,
            normalize_h=True, normalize_bands=True,
            bandwidth=bandwidth,
        )
        model2.fit(X_sel, d_sel)
        all_H2.append(model2.H_.copy())
        loss2 = model2.errors_[-1][1] if model2.errors_ else np.inf
        all_loss2.append(loss2)

    return consensus_H_trimmed(all_H2, all_loss2), selected.sum()


def run_consensus_fs_warmstart(X_mix, distances, seed, n_runs, K=4,
                               fs_fraction=0.15, bandwidth=5):
    """Consensus FS with warm start: use each restart's Stage1 H as init for Stage2."""
    from experimental.beta_nmf import _group_by_distance

    # Stage 1: N independent NMFs
    all_W, all_H, all_loss = [], [], []
    models = []
    for r in range(n_runs):
        model = BetaMultibandNMF(
            n_components=K, beta=2.0, max_iter=500,
            random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            bandwidth=bandwidth,
        )
        model.fit(X_mix, distances)
        W_full = model.get_W_full()
        all_W.append(W_full)
        all_H.append(model.H_.copy())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
        models.append(model)

    # Consensus W → feature selection (same as above)
    best_idx = int(np.argmin(all_loss))
    matched_W = match_W_to_ref(all_W, all_H, best_idx)
    stacked_W = np.stack(matched_W, axis=0)
    n = stacked_W.shape[0]
    trim_n = max(1, int(n * 0.1))
    sorted_W = np.sort(stacked_W, axis=0)
    trimmed_W = sorted_W[trim_n:n - trim_n]
    if trimmed_W.shape[0] == 0:
        trimmed_W = sorted_W
    consensus_W = np.maximum(np.mean(trimmed_W, axis=0), 0)

    scores = entropy_specificity(consensus_W)
    selected = select_features(scores, distances, top_fraction=fs_fraction,
                               scope="per_band")

    X_sel = X_mix[selected]
    d_sel = distances[selected]

    # Stage 2: warm-start from each restart's Stage1 H
    all_H2, all_loss2 = [], []
    for r in range(n_runs):
        H_init = all_H[r]
        model2 = BetaMultibandNMF(
            n_components=K, beta=1.0, max_iter=500,
            random_state=seed + r * 7 + 1000,
            normalize_h=True, normalize_bands=True,
            bandwidth=bandwidth,
        )
        model2.fit(X_sel, d_sel, H_init=H_init)
        all_H2.append(model2.H_.copy())
        loss2 = model2.errors_[-1][1] if model2.errors_ else np.inf
        all_loss2.append(loss2)

    return consensus_H_trimmed(all_H2, all_loss2), selected.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-runs", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "consensus_fs.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed}", flush=True)

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # Standard (independent FS, consensus H)
        t0 = time.time()
        H_std = run_standard_consensus(X_mix, distances, seed, args.n_runs, K)
        elapsed = time.time() - t0
        r = evaluate(H_std, true_fracs, "Standard_ConsC3", elapsed, seed)
        all_results.append(r)
        print(f"  Standard ConsC3     : MAE={r['MAE']:.5f} ({elapsed:.1f}s)", flush=True)

        # Consensus FS (shared features, fresh Stage2 inits)
        t0 = time.time()
        H_cfs, n_sel = run_consensus_fs(X_mix, distances, seed, args.n_runs, K)
        elapsed = time.time() - t0
        r = evaluate(H_cfs, true_fracs, "ConsFS_ConsC3", elapsed, seed)
        all_results.append(r)
        print(f"  ConsFS ConsC3       : MAE={r['MAE']:.5f} ({elapsed:.1f}s, "
              f"{n_sel} features)", flush=True)

        # Consensus FS with warm start
        t0 = time.time()
        H_cfs_ws, n_sel_ws = run_consensus_fs_warmstart(
            X_mix, distances, seed, args.n_runs, K)
        elapsed = time.time() - t0
        r = evaluate(H_cfs_ws, true_fracs, "ConsFS_Warm_ConsC3", elapsed, seed)
        all_results.append(r)
        print(f"  ConsFS+Warm ConsC3  : MAE={r['MAE']:.5f} ({elapsed:.1f}s, "
              f"{n_sel_ws} features)", flush=True)

        pd.DataFrame(all_results).to_csv(outfile, index=False)
        gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}", flush=True)
    print("=== Summary ===", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
