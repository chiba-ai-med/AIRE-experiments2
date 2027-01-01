#!/usr/bin/env python3
"""Round 5 Section 1: Corrected ablation study.

Fixes Round 4 ablation bugs:
1. 'No bandwidth' now uses normalize_bands=False (not just bw=1)
2. 'Single stage' now uses BetaMultibandNMF directly (not TwoStageNMF with 100% FS)
3. Added: normalize_bands=False + bw=1 (truly flat NMF)

Usage:
  python -I src/round5_corrected_ablation.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/corrected_ablation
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
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import BetaMultibandNMF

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


def evaluate(H_est, true_fracs, method_name, elapsed, seed):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }


def run_single_stage(X_mix, distances, K, beta, seed, max_iter, bandwidth,
                     normalize_bands):
    """Truly single-stage NMF (no feature selection, no two-stage)."""
    model = BetaMultibandNMF(
        n_components=K, beta=beta, max_iter=max_iter,
        random_state=seed, normalize_h=True,
        normalize_bands=normalize_bands, bandwidth=bandwidth,
    )
    model.fit(X_mix, distances)
    return model.H_


def run_twostage(X_mix, distances, K, seed, max_iter, **kwargs):
    """Two-stage NMF with configurable parameters."""
    model = TwoStageNMF(
        n_components=K, max_iter=max_iter, random_state=seed,
        fs_method="entropy", fs_scope="per_band",
        normalize_h=True, **kwargs,
    )
    model.fit(X_mix, distances)
    return model.H_


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    MI = args.max_iter
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "corrected_ablation.csv")

    # Define configs: (name, function, kwargs)
    configs = [
        # --- Full model (baseline) ---
        ("Full_bw5_FS15_FrobKL", "twostage",
         dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=5, normalize_bands=True)),

        # --- Bandwidth ablation (CORRECTED) ---
        ("bw=1_norm=True", "twostage",
         dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=1, normalize_bands=True)),
        ("bw=1_norm=False", "twostage",
         dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=1, normalize_bands=False)),
        ("bw=5_norm=False", "twostage",
         dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=5, normalize_bands=False)),
        ("bw=2", "twostage",
         dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=2, normalize_bands=True)),
        ("bw=3", "twostage",
         dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=3, normalize_bands=True)),
        ("bw=10", "twostage",
         dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=10, normalize_bands=True)),

        # --- Feature selection ablation ---
        ("FS_5pct", "twostage",
         dict(fs_fraction=0.05, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=5, normalize_bands=True)),
        ("FS_30pct", "twostage",
         dict(fs_fraction=0.30, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=5, normalize_bands=True)),
        ("FS_50pct", "twostage",
         dict(fs_fraction=0.50, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=5, normalize_bands=True)),
        ("No_FS(100%)", "twostage",
         dict(fs_fraction=1.0, stage1_beta=2.0, stage2_beta=1.0,
              bandwidth=5, normalize_bands=True)),

        # --- Loss function ablation ---
        ("S1=KL_S2=KL", "twostage",
         dict(fs_fraction=0.15, stage1_beta=1.0, stage2_beta=1.0,
              bandwidth=5, normalize_bands=True)),
        ("S1=Frob_S2=Frob", "twostage",
         dict(fs_fraction=0.15, stage1_beta=2.0, stage2_beta=2.0,
              bandwidth=5, normalize_bands=True)),

        # --- Single-stage (CORRECTED: truly single stage, no TwoStageNMF) ---
        ("SingleStage_KL_bw5", "single",
         {"beta": 1.0, "bandwidth": 5, "normalize_bands": True}),
        ("SingleStage_Frob_bw5", "single",
         {"beta": 2.0, "bandwidth": 5, "normalize_bands": True}),
        ("SingleStage_KL_flat", "single",
         {"beta": 1.0, "bandwidth": 1, "normalize_bands": False}),
        ("SingleStage_Frob_flat", "single",
         {"beta": 2.0, "bandwidth": 1, "normalize_bands": False}),
    ]

    for seed in args.seeds:
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)
        print(f"\nSeed {seed}", flush=True)

        for name, mode, cfg in configs:
            t0 = time.time()
            try:
                if mode == "twostage":
                    H = run_twostage(X_mix, distances, K, seed, MI, **cfg)
                elif mode == "single":
                    H = run_single_stage(
                        X_mix, distances, K, cfg["beta"],
                        seed, MI, cfg["bandwidth"], cfg["normalize_bands"],
                    )
                elapsed = time.time() - t0
                r = evaluate(H, true_fracs, name, elapsed, seed)
                all_results.append(r)
                print(f"  {name:30s}: MAE={r['MAE']:.5f} r={r['mean_pearson_r']:.4f} "
                      f"({elapsed:.1f}s)", flush=True)
            except Exception as e:
                elapsed = time.time() - t0
                all_results.append({
                    "method": name, "seed": seed,
                    "MAE": np.nan, "RMSE": np.nan,
                    "mean_pearson_r": np.nan, "elapsed_seconds": elapsed,
                })
                print(f"  {name:30s}: FAILED ({e})", flush=True)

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
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
