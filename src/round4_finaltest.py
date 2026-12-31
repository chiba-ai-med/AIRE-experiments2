#!/usr/bin/env python3
"""Round 4 Phase 6: Final test with held-out seeds.

Runs frozen methods on final test seeds (10000-19000).
These seeds have never been used in development or validation.

Usage:
  OMP_NUM_THREADS=4 python -I src/round4_finaltest.py \
    --sim-dir output/simulation_100000 --outdir results/round4/finaltest --n-repeats 10
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF as skNMF

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures
)
from experimental.beta_nmf import BetaMultibandNMF
from experimental.hybrid_nmf import TwoStageNMF
from experimental.thunder_reimpl import run_thunder_python


def load_simulation(sim_dir):
    X_bulk = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(sim_dir, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"]
    )
    cells = pd.read_csv(
        os.path.join(sim_dir, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"]
    )
    distances = (features["bin_j"] - features["bin_i"]).values
    pure_types = ["CD4_SP_thymocyte", "DN_thymocyte",
                  "DP_thymocyte", "Mature_Treg_GFP"]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances


def evaluate(H_est, true_fracs, method_name, elapsed, rep, seed, extra=None):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    result = {
        "method": method_name, "repeat": rep, "seed": seed,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "mean_spearman_rho": m["mean_spearman_rho"],
        "elapsed_seconds": elapsed,
    }
    if extra:
        result.update(extra)
    return result


def run_consensus_twostage(X, distances, K, n_runs, seed, max_iter=500,
                           fs_fraction=0.30, strategy="best"):
    all_H = []
    all_loss = []
    for run_i in range(n_runs):
        model = TwoStageNMF(
            n_components=K, max_iter=max_iter,
            random_state=seed + run_i * 7,
            fs_method="entropy", fs_fraction=fs_fraction,
            fs_scope="per_band",
            stage1_beta=2.0, stage2_beta=1.0,
        )
        model.fit(X, distances)
        H = model.get_H_normalized()
        all_H.append(H)
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
    best_idx = np.argmin(all_loss)
    return all_H[best_idx], {"n_runs": n_runs, "best_loss": float(all_loss[best_idx])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading full-genome simulation data...", flush=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    N = X_pure.shape[0]
    print(f"  {N} features, K={K}, M={args.M}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "finaltest.csv")
    MI = args.max_iter

    for rep in range(args.n_repeats):
        seed = 10000 + rep * 1000
        print(f"\n{'='*60}", flush=True)
        print(f"Final test repeat {rep}/{args.n_repeats} (seed={seed})", flush=True)
        print(f"{'='*60}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        def ev(H, name, t0, extra=None):
            r = evaluate(H, true_fracs, name, time.time()-t0, rep, seed, extra)
            all_results.append(r)
            print(f"  {name:40s}: MAE={r['MAE']:.5f}, r={r['mean_pearson_r']:.5f} "
                  f"({r['elapsed_seconds']:.1f}s)", flush=True)
            pd.DataFrame(all_results).to_csv(outfile, index=False)

        # StdNMF baseline
        t0 = time.time()
        sk = skNMF(n_components=K, init="random", random_state=seed, max_iter=MI)
        sk.fit_transform(np.maximum(X_mix, 0))
        ev(sk.components_, "StdNMF", t0)

        # RIPHAMMER baseline
        import riphammer
        t0 = time.time()
        rip = riphammer.MultibandNMF(
            n_components=K, max_iter=MI, random_state=seed,
            mode="single", normalize_h=True, normalize_bands=True,
        )
        rip.fit(X_mix, distances, verbose=False)
        ev(rip.H_, "RIPHAMMER_baseline", t0)

        # Frozen method 1: S4_bw5_ent+KL_15pct
        t0 = time.time()
        ts_bw5 = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=seed,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.15,
            stage1_beta=2.0, stage2_beta=1.0, bandwidth=5,
        )
        ts_bw5.fit(X_mix, distances)
        ev(ts_bw5.H_, "FROZEN_S4_bw5_ent+KL_15pct", t0)

        # Frozen method 2: ConsFS+KL_5run_best_30pct
        t0 = time.time()
        H_c, info = run_consensus_twostage(
            X_mix, distances, K, n_runs=5, seed=seed,
            max_iter=MI, fs_fraction=0.30, strategy="best",
        )
        ev(H_c, "FROZEN_ConsFS+KL_5run_best_30pct", t0, info)

        # THUNDER Python (reference)
        t0 = time.time()
        H_tp, _, _, _ = run_thunder_python(X_mix, K, seed=seed, max_iter=MI)
        ev(H_tp, "THUNDER_py_fixed", t0)

    # Final summary
    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}", flush=True)
    print(f"Final test: {len(df)} results saved to {outfile}", flush=True)
    print(f"{'='*60}", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print("\nFinal test summary:", flush=True)
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
