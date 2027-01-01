#!/usr/bin/env python3
"""Round 5 Section 5: Consensus Feature Selection.

Instead of single FS run, aggregate feature selection across multiple
NMF initializations to get more stable feature sets.

Methods:
  F1: Frequency-based (feature selected in >= threshold fraction of runs)
  F2: Score aggregation (average entropy score across runs, then threshold)
  F3: Component-wise (per-component frequency threshold)

Usage:
  python -I src/round5_consensus_features.py [--quick]
"""
import os
import sys
import time
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import BetaMultibandNMF
from experimental.feature_selection import (
    entropy_specificity, select_features, _scale_adjusted_W,
)

SIMDIR = "output/simulation_100000"
OUTDIR = "results/round5/consensus_features"
K = 4
M = 20
ALPHA = 1.0


def load_simulation():
    X_bulk = np.load(os.path.join(SIMDIR, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(SIMDIR, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"],
    )
    cells = pd.read_csv(
        os.path.join(SIMDIR, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"],
    )
    distances = (features["bin_j"] - features["bin_i"]).values
    pure_types = [
        "CD4_SP_thymocyte", "DN_thymocyte",
        "DP_thymocyte", "Mature_Treg_GFP",
    ]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances


def run_stage1_multiple(X_mix, distances, n_runs, seed):
    """Run Stage1 NMF n_runs times and collect feature scores."""
    all_scores = []
    all_selections = []
    all_W = []
    all_H = []

    for i in range(n_runs):
        init_seed = seed + i * 7
        stage1 = BetaMultibandNMF(
            n_components=K, beta=2.0, max_iter=200,
            random_state=init_seed,
            normalize_h=True, normalize_bands=True,
        )
        stage1.fit(X_mix, distances, verbose=False)
        W = stage1.get_W_full()
        H = stage1.H_.copy()
        all_W.append(W)
        all_H.append(H)

        scores = entropy_specificity(W, H)
        all_scores.append(scores)

        selected = select_features(
            scores, distances, top_fraction=0.30, scope="per_band"
        )
        all_selections.append(selected)

    return all_scores, all_selections, all_W, all_H


def f1_frequency_based(all_selections, distances, threshold=0.5):
    """F1: Select features chosen in >= threshold fraction of runs."""
    n_runs = len(all_selections)
    N = len(all_selections[0])
    freq = np.zeros(N)
    for sel in all_selections:
        freq += sel.astype(float)
    freq /= n_runs
    return freq >= threshold


def f2_score_aggregation(all_scores, distances, top_fraction=0.30):
    """F2: Average entropy scores across runs, then apply threshold."""
    stacked = np.stack(all_scores, axis=0)
    avg_scores = np.mean(stacked, axis=0)
    return select_features(avg_scores, distances, top_fraction, scope="per_band")


def f3_component_wise(all_W, all_H, distances, top_fraction=0.30):
    """F3: Per-component frequency threshold."""
    n_runs = len(all_W)
    N = all_W[0].shape[0]
    component_freq = np.zeros((N, K))

    ref_H = all_H[0]
    for i in range(n_runs):
        W = all_W[i]
        H = all_H[i]
        if i > 0:
            perm, _ = hungarian_match_corr(
                normalize_H_colsum1(H).T,
                normalize_H_colsum1(ref_H).T,
            )
            inv_perm = np.argsort(perm)
            W = W[:, inv_perm]

        dominant = np.argmax(W, axis=1)
        for j in range(N):
            component_freq[j, dominant[j]] += 1

    component_freq /= n_runs
    stability = component_freq.max(axis=1)
    return select_features(stability, distances, top_fraction, scope="per_band")


def run_stage2_with_selection(X_mix, distances, selected, seed, n_stage2=5):
    """Run Stage2 NMF on selected features, best-of-N."""
    X_sel = X_mix[selected]
    dist_sel = distances[selected]

    best_H = None
    best_loss = np.inf
    for i in range(n_stage2):
        model = BetaMultibandNMF(
            n_components=K, beta=1.0, max_iter=500,
            random_state=seed + 1000 + i * 13,
            normalize_h=True, normalize_bands=True,
        )
        model.fit(X_sel, dist_sel, verbose=False)
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        if loss < best_loss:
            best_loss = loss
            best_H = model.H_.copy()

    return normalize_H_colsum1(best_H)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    X_pure, distances = load_simulation()
    N = X_pure.shape[0]
    print(f"Loaded: {N} features, K={K}", flush=True)

    seeds = [5000, 6000, 7000, 8000, 9000]
    n_stage1_values = [3, 5, 10, 20]
    if args.quick:
        n_stage1_values = [3, 5]

    all_results = []
    outfile = os.path.join(OUTDIR, "consensus_features_results.csv")

    for seed in seeds:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed}", flush=True)
        print(f"{'='*60}", flush=True)

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, M, ALPHA, rng)

        max_n = max(n_stage1_values)
        print(f"  Running {max_n} Stage1 NMFs...", flush=True)
        t0 = time.time()
        all_scores, all_sels, all_W, all_H = run_stage1_multiple(
            X_mix, distances, max_n, seed
        )
        s1_time = time.time() - t0
        print(f"  Stage1 done ({s1_time:.1f}s)", flush=True)

        for n_s1 in n_stage1_values:
            scores_sub = all_scores[:n_s1]
            sels_sub = all_sels[:n_s1]
            W_sub = all_W[:n_s1]
            H_sub = all_H[:n_s1]

            methods = {
                "F1_freq50": lambda: f1_frequency_based(sels_sub, distances, 0.5),
                "F1_freq70": lambda: f1_frequency_based(sels_sub, distances, 0.7),
                "F1_freq30": lambda: f1_frequency_based(sels_sub, distances, 0.3),
                "F2_avg_score": lambda: f2_score_aggregation(scores_sub, distances, 0.30),
                "F3_component": lambda: f3_component_wise(W_sub, H_sub, distances, 0.30),
                "single_run": lambda: sels_sub[0],
            }

            for mname, mfunc in methods.items():
                t0 = time.time()
                selected = mfunc()
                n_sel = selected.sum()

                H_est = run_stage2_with_selection(
                    X_mix, distances, selected, seed, n_stage2=5
                )
                elapsed = time.time() - t0

                perm, _ = hungarian_match_corr(H_est.T, true_fracs)
                metrics = compute_full_metrics(H_est.T, true_fracs, perm)

                row = {
                    "seed": seed, "n_stage1": n_s1,
                    "method": mname,
                    "n_selected": int(n_sel),
                    "frac_selected": float(n_sel / N),
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "mean_pearson_r": metrics["mean_pearson_r"],
                    "elapsed": elapsed,
                }
                all_results.append(row)

            current = [r for r in all_results
                       if r["seed"] == seed and r["n_stage1"] == n_s1]
            best = min(current, key=lambda x: x["MAE"])
            print(f"  n_s1={n_s1:2d}: best={best['method']:15s} "
                  f"MAE={best['MAE']:.5f} nsel={best['n_selected']}", flush=True)

        pd.DataFrame(all_results).to_csv(outfile, index=False)

    print(f"\nResults saved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
