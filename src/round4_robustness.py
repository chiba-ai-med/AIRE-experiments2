#!/usr/bin/env python3
"""Round 4: Noise robustness experiment.

Tests how methods degrade under increasing Gaussian noise added to the Hi-C
mixture matrix. Noise levels: 0%, 10%, 25%, 50%, 100% of signal std.

Usage:
  OMP_NUM_THREADS=4 python -I src/round4_robustness.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round4/robustness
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
from sklearn.decomposition import NMF as skNMF

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics,
    normalize_H_colsum1, generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import BetaMultibandNMF
from experimental.thunder_reimpl import run_thunder_python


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
    pure_types = [
        "CD4_SP_thymocyte", "DN_thymocyte",
        "DP_thymocyte", "Mature_Treg_GFP",
    ]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances


def evaluate(H_est, true_fracs, method_name, elapsed, seed, noise_level):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed, "noise_level": noise_level,
        "MAE": m["MAE"], "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }


def add_noise(X_mix, noise_fraction, rng):
    if noise_fraction == 0:
        return X_mix
    signal_std = np.std(X_mix[X_mix > 0])
    noise = rng.normal(0, signal_std * noise_fraction, size=X_mix.shape)
    X_noisy = X_mix + noise
    X_noisy = np.maximum(X_noisy, 0)
    return X_noisy


METHOD_NAMES = [
    "StdNMF_Frob", "FS_ent+KL_30pct", "ConsFS+KL_5run",
    "THUNDER_py", "RIPHAMMER_orig",
]

NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5, 1.0]


def run_method(name, X_mix, distances, K, MI, seed):
    if name == "StdNMF_Frob":
        model = skNMF(n_components=K, init="random", random_state=seed,
                       max_iter=MI, solver="mu", beta_loss="frobenius")
        model.fit(np.maximum(X_mix, 0))
        return model.components_

    elif name == "FS_ent+KL_30pct":
        ts = TwoStageNMF(n_components=K, max_iter=MI, random_state=seed,
                          fs_method="entropy", fs_scope="per_band",
                          fs_fraction=0.30, stage1_beta=2.0, stage2_beta=1.0)
        ts.fit(X_mix, distances)
        return ts.H_

    elif name == "ConsFS+KL_5run":
        best_H, best_loss = None, np.inf
        for ri in range(5):
            ts = TwoStageNMF(n_components=K, max_iter=MI,
                              random_state=seed + ri * 7,
                              fs_method="entropy", fs_scope="per_band",
                              fs_fraction=0.30, stage1_beta=2.0, stage2_beta=1.0)
            ts.fit(X_mix, distances)
            loss = ts.errors_[-1][1] if ts.errors_ else np.inf
            if loss < best_loss:
                best_loss, best_H = loss, ts.H_.copy()
            del ts
        gc.collect()
        return best_H

    elif name == "THUNDER_py":
        H, W, selected, info = run_thunder_python(X_mix, K, max_iter=MI, seed=seed, nrun=1)
        return H

    elif name == "RIPHAMMER_orig":
        model = BetaMultibandNMF(n_components=K, max_iter=MI, beta=2.0,
                                  random_state=seed)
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
    parser.add_argument("--use-chr19", action="store_true",
                        help="Use only chr19 features for speed")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)

    if args.use_chr19:
        features = pd.read_csv(
            os.path.join(args.sim_dir, "features.tsv"), sep="\t", header=None,
            names=["chr", "bin_i", "bin_j"],
        )
        mask = features["chr"] == "chr19"
        X_pure = X_pure[mask.values]
        distances = distances[mask.values]
        print(f"Using chr19 only: {X_pure.shape[0]} features")

    K = X_pure.shape[1]
    MI = args.max_iter
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "robustness.csv")

    for seed in args.seeds:
        rng_mix = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng_mix)
        print(f"\nSeed {seed}", flush=True)

        for noise_level in NOISE_LEVELS:
            rng_noise = np.random.RandomState(seed + int(noise_level * 1000))
            X_noisy = add_noise(X_mix, noise_level, rng_noise)
            print(f"  Noise level: {noise_level*100:.0f}%", flush=True)

            for method_name in METHOD_NAMES:
                t0 = time.time()
                try:
                    H = run_method(method_name, X_noisy, distances, K, MI, seed)
                    elapsed = time.time() - t0
                    r = evaluate(H, true_fracs, method_name, elapsed, seed, noise_level)
                    all_results.append(r)
                    print(f"    {method_name:30s}: MAE={r['MAE']:.5f} ({elapsed:.1f}s)",
                          flush=True)
                except Exception as e:
                    elapsed = time.time() - t0
                    all_results.append({
                        "method": method_name, "seed": seed,
                        "noise_level": noise_level,
                        "MAE": np.nan, "mean_pearson_r": np.nan,
                        "elapsed_seconds": elapsed,
                    })
                    print(f"    {method_name:30s}: FAILED ({e})", flush=True)
                gc.collect()

        df = pd.DataFrame(all_results)
        df.to_csv(outfile, index=False)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\nSaved {len(df)} rows to {outfile}", flush=True)

    print("\nSummary by noise level:")
    for nl in NOISE_LEVELS:
        sub = df[df["noise_level"] == nl]
        s = sub.groupby("method")["MAE"].mean().sort_values()
        print(f"\n  Noise {nl*100:.0f}%:")
        for m, v in s.items():
            print(f"    {m:30s}: MAE={v:.4f}")


if __name__ == "__main__":
    main()
