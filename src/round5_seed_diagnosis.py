#!/usr/bin/env python3
"""Round 5 Phase 2: Seed 6000 failure diagnosis.

Analyzes why RIPHAMMER best-of-5 fails badly on seed 6000 (MAE=0.059)
while THUNDER R achieves MAE=0.033.

Outputs:
  results/round5/seed_diagnosis/

Usage:
  python -I src/round5_seed_diagnosis.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import BetaMultibandNMF
from experimental.feature_selection import entropy_specificity, select_features

SIMDIR = "output/simulation_100000"
OUTDIR = "results/round5/seed_diagnosis"
SEEDS = [5000, 6000, 7000, 8000, 9000]
K = 4
M = 20
ALPHA = 1.0
N_INIT = 50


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


def analyze_true_H(seed, X_pure, distances):
    """Section 2.1: Analyze true mixing fractions."""
    rng = np.random.RandomState(seed)
    X_mix, true_fracs = generate_mixtures(X_pure, M, ALPHA, rng)

    result = {"seed": seed}
    for k in range(K):
        col = true_fracs[:, k]
        result[f"ct{k}_mean"] = col.mean()
        result[f"ct{k}_std"] = col.std()
        result[f"ct{k}_min"] = col.min()
        result[f"ct{k}_max"] = col.max()

    corr_mat = np.corrcoef(true_fracs.T)
    result["max_ct_corr"] = np.max(np.abs(corr_mat[np.triu_indices(K, k=1)]))
    result["mean_ct_corr"] = np.mean(np.abs(corr_mat[np.triu_indices(K, k=1)]))

    from numpy.linalg import svd, cond
    U, S, Vt = svd(true_fracs, full_matrices=False)
    result["condition_number"] = float(cond(true_fracs))
    result["effective_rank"] = float((S ** 2).sum() ** 2 / (S ** 4).sum())
    for i, s in enumerate(S[:K]):
        result[f"sv{i}"] = float(s)

    entropies = []
    for m in range(M):
        p = true_fracs[m]
        p = p[p > 0]
        entropies.append(float(-np.sum(p * np.log(p + 1e-20))))
    result["entropy_mean"] = np.mean(entropies)
    result["entropy_min"] = np.min(entropies)
    result["entropy_max"] = np.max(entropies)

    from scipy.spatial.distance import cosine
    cos_sims = []
    for i in range(K):
        for j in range(i + 1, K):
            cos_sims.append(1.0 - cosine(true_fracs[:, i], true_fracs[:, j]))
    result["max_cosine_sim"] = max(cos_sims)
    result["mean_cosine_sim"] = np.mean(cos_sims)

    return result, X_mix, true_fracs


def analyze_initializations(seed, X_mix, true_fracs, X_pure, distances, n_init=N_INIT):
    """Section 2.3: Run n_init initializations and analyze."""
    N = X_mix.shape[0]
    results = []

    for init_idx in range(n_init):
        init_seed = seed * 100 + init_idx
        t0 = time.time()

        model = TwoStageNMF(
            n_components=K, stage1_beta=2.0, stage2_beta=1.0,
            max_iter=500, random_state=init_seed,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=0.15, bandwidth=5,
        )
        model.fit(X_mix, distances)
        elapsed = time.time() - t0

        H_est = model.get_H_normalized().T
        perm, mean_corr = hungarian_match_corr(H_est, true_fracs)
        metrics = compute_full_metrics(H_est, true_fracs, perm)

        stage1_H = normalize_H_colsum1(model.stage1_H_).T
        perm1, _ = hungarian_match_corr(stage1_H, true_fracs)
        m1 = compute_full_metrics(stage1_H, true_fracs, perm1)

        n_selected = model.selected_features_.sum() if model.selected_features_ is not None else N
        stage2_loss = model.errors_[-1][1] if model.errors_ else np.nan

        # Common-loss: reconstruct all features with this H
        H_raw = model.H_
        from scipy.optimize import nnls as nnls_func
        W_common = np.zeros((N, K))
        for i in range(N):
            w, _ = nnls_func(H_raw.T, X_mix[i])
            W_common[i] = w
        common_frob = np.sum((X_mix - W_common @ H_raw) ** 2)
        common_kl = np.sum(X_mix * np.log((X_mix + 1e-20) / (W_common @ H_raw + 1e-20)) - X_mix + W_common @ H_raw)

        row = {
            "seed": seed, "init_idx": init_idx, "init_seed": init_seed,
            "MAE": metrics["MAE"], "RMSE": metrics["RMSE"],
            "mean_pearson_r": metrics["mean_pearson_r"],
            "stage1_MAE": m1["MAE"], "stage1_r": m1["mean_pearson_r"],
            "stage2_loss": stage2_loss,
            "common_frob_loss": common_frob,
            "common_kl_loss": common_kl,
            "n_selected": n_selected,
            "elapsed": elapsed,
        }
        for k_idx in range(K):
            row[f"per_type_MAE_{k_idx}"] = metrics["per_type_MAE"][k_idx]
            row[f"per_type_r_{k_idx}"] = metrics["per_type_pearson_r"][k_idx]
            row[f"per_type_bias_{k_idx}"] = metrics["per_type_bias"][k_idx]

        results.append(row)

        if (init_idx + 1) % 10 == 0:
            print(f"  seed={seed} init {init_idx+1}/{n_init}: "
                  f"MAE={metrics['MAE']:.4f} S1={m1['MAE']:.4f} "
                  f"nsel={n_selected}", flush=True)

    return pd.DataFrame(results)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    X_pure, distances = load_simulation()
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    # 2.1: True H analysis
    print("\n=== Section 2.1: True H analysis ===", flush=True)
    h_analysis = []
    all_mix = {}
    all_fracs = {}
    for seed in SEEDS:
        result, X_mix, true_fracs = analyze_true_H(seed, X_pure, distances)
        h_analysis.append(result)
        all_mix[seed] = X_mix
        all_fracs[seed] = true_fracs
        print(f"  Seed {seed}: cond={result['condition_number']:.2f} "
              f"eff_rank={result['effective_rank']:.2f} "
              f"max_corr={result['max_ct_corr']:.3f} "
              f"entropy={result['entropy_mean']:.3f}", flush=True)

    pd.DataFrame(h_analysis).to_csv(
        os.path.join(OUTDIR, "true_H_analysis.csv"), index=False
    )

    # 2.3: Initialization analysis (all seeds, 50 inits each)
    print("\n=== Section 2.3: Initialization analysis ===", flush=True)
    all_init_results = []
    for seed in SEEDS:
        print(f"\nSeed {seed}:", flush=True)
        df = analyze_initializations(
            seed, all_mix[seed], all_fracs[seed], X_pure, distances, n_init=N_INIT
        )
        all_init_results.append(df)
        df.to_csv(os.path.join(OUTDIR, f"init_analysis_seed{seed}.csv"), index=False)

        best_mae = df["MAE"].min()
        worst_mae = df["MAE"].max()
        median_mae = df["MAE"].median()
        best_by_s2loss = df.loc[df["stage2_loss"].idxmin(), "MAE"]
        best_by_common_frob = df.loc[df["common_frob_loss"].idxmin(), "MAE"]
        best_by_common_kl = df.loc[df["common_kl_loss"].idxmin(), "MAE"]

        print(f"  Oracle best MAE: {best_mae:.4f}", flush=True)
        print(f"  Worst MAE: {worst_mae:.4f}", flush=True)
        print(f"  Median MAE: {median_mae:.4f}", flush=True)
        print(f"  Best by Stage2 loss: {best_by_s2loss:.4f}", flush=True)
        print(f"  Best by common Frob: {best_by_common_frob:.4f}", flush=True)
        print(f"  Best by common KL: {best_by_common_kl:.4f}", flush=True)

        # Correlation between losses and true MAE
        for loss_col in ["stage2_loss", "common_frob_loss", "common_kl_loss"]:
            r, p = stats.spearmanr(df[loss_col], df["MAE"])
            print(f"  {loss_col} vs MAE: Spearman r={r:.3f} p={p:.4f}", flush=True)

    combined = pd.concat(all_init_results, ignore_index=True)
    combined.to_csv(os.path.join(OUTDIR, "init_analysis_all.csv"), index=False)

    # Summary
    print("\n=== Summary ===", flush=True)
    summary = combined.groupby("seed").agg(
        oracle_best_MAE=("MAE", "min"),
        median_MAE=("MAE", "median"),
        worst_MAE=("MAE", "max"),
        MAE_std=("MAE", "std"),
        best_by_s2loss_idx=("stage2_loss", "idxmin"),
    )
    for seed in SEEDS:
        s2_idx = summary.loc[seed, "best_by_s2loss_idx"]
        summary.loc[seed, "s2loss_selected_MAE"] = combined.loc[s2_idx, "MAE"]
    print(summary.to_string(), flush=True)

    print(f"\nSaved results to {OUTDIR}/", flush=True)


if __name__ == "__main__":
    main()
