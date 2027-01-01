#!/usr/bin/env python3
"""Round 5 Section 13: Noise Robustness.

Tests RIPHAMMER C3 and THUNDER R under increasing noise levels.
Noise types:
  1. Poisson resampling (multiplicative, biologically motivated)
  2. Gaussian additive noise (SNR-based)
  3. Zero-inflation (random dropout of features)

Usage:
  python -I src/round5_noise_robustness.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/noise_robustness
"""
import argparse
import gc
import os
import subprocess
import sys
import tempfile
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

PURE_TYPES = ["CD4_SP_thymocyte", "DN_thymocyte",
              "DP_thymocyte", "Mature_Treg_GFP"]
RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"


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


def consensus_C3(all_H, all_loss, trim_frac=0.1):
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


def evaluate(H, true_fracs, method_name, elapsed, seed, noise_type,
             noise_level):
    H_norm = normalize_H_colsum1(H)
    perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
    m = compute_full_metrics(H_norm.T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed,
        "noise_type": noise_type, "noise_level": noise_level,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }


def add_poisson_noise(X, scale, rng):
    """Poisson resampling: treat X*scale as rates, resample, divide back."""
    rates = np.maximum(X * scale, 0)
    noisy = rng.poisson(rates).astype(float) / scale
    return noisy


def add_gaussian_noise(X, snr_db, rng):
    """Additive Gaussian noise at specified SNR (dB)."""
    signal_power = np.mean(X ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = rng.normal(0, np.sqrt(noise_power), X.shape)
    return np.maximum(X + noise, 0)


def add_zero_inflation(X, dropout_rate, rng):
    """Random dropout: set fraction of entries to zero."""
    mask = rng.random(X.shape) > dropout_rate
    return X * mask


def consensus_C4_median(all_H, all_loss):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    return np.maximum(np.median(stacked, axis=0), 0)


def _run_riphammer_multi(X_mix, distances, seed, n_runs=10, K=4):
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
    return all_H, all_loss


def run_riphammer_c3(X_mix, distances, seed, n_runs=10, K=4):
    all_H, all_loss = _run_riphammer_multi(X_mix, distances, seed, n_runs, K)
    return consensus_C3(all_H, all_loss)


def run_thunder_r(X_mix, seed, nrun=1, K=4):
    with tempfile.TemporaryDirectory() as tmpdir:
        X_path = os.path.join(tmpdir, "X.csv")
        H_path = os.path.join(tmpdir, "H.csv")
        pd.DataFrame(X_mix).to_csv(X_path, index=False)

        r_script = f"""
library(NMF)
library(thundeR)
set.seed({seed})
X <- as.matrix(read.csv("{X_path}"))
X[X < 0] <- 0
result <- thunder(X, k={K}, nrun={nrun})
H <- result@fit@H
write.csv(H, "{H_path}", row.names=FALSE)
"""
        script_path = os.path.join(tmpdir, "run.R")
        with open(script_path, 'w') as f:
            f.write(r_script)

        t0 = time.time()
        proc = subprocess.run(
            [RSCRIPT, script_path],
            capture_output=True, text=True, timeout=7200
        )
        elapsed = time.time() - t0

        if proc.returncode != 0:
            return None, elapsed

        H = pd.read_csv(H_path).values
        return H, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--skip-thunder", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    noise_configs = [
        ("none", 0.0),
        ("poisson", 100),
        ("poisson", 10),
        ("poisson", 1),
        ("gaussian", 30),
        ("gaussian", 20),
        ("gaussian", 10),
        ("zero_inflation", 0.1),
        ("zero_inflation", 0.3),
        ("zero_inflation", 0.5),
    ]

    logfile = os.path.join(args.outdir, "noise_robustness_log.txt")
    all_results = []
    outfile = os.path.join(args.outdir, "noise_robustness.csv")

    for seed in args.seeds:
        msg = f"\n{'='*60}\nSeed {seed}"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        rng_mix = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha,
                                              rng_mix)

        for noise_type, noise_level in noise_configs:
            rng_noise = np.random.RandomState(seed + 42)

            if noise_type == "none":
                X_noisy = X_mix.copy()
            elif noise_type == "poisson":
                X_noisy = add_poisson_noise(X_mix, noise_level, rng_noise)
            elif noise_type == "gaussian":
                X_noisy = add_gaussian_noise(X_mix, noise_level, rng_noise)
            elif noise_type == "zero_inflation":
                X_noisy = add_zero_inflation(X_mix, noise_level, rng_noise)

            label = f"{noise_type}_{noise_level}" if noise_type != "none" \
                else "none"

            # RIPHAMMER: run once, produce both C3 and C4
            t0 = time.time()
            all_H, all_loss = _run_riphammer_multi(
                X_noisy, distances, seed, args.n_runs, K)
            elapsed = time.time() - t0

            H_c3 = consensus_C3(all_H, all_loss)
            r = evaluate(H_c3, true_fracs, "RIPHAMMER_C3", elapsed, seed,
                         noise_type, noise_level)
            all_results.append(r)
            msg = (f"  {label:20s} RIP_C3:    MAE={r['MAE']:.5f} "
                   f"({elapsed:.1f}s)")
            print(msg, flush=True)
            with open(logfile, "a") as f:
                f.write(msg + "\n")

            H_c4 = consensus_C4_median(all_H, all_loss)
            r = evaluate(H_c4, true_fracs, "RIPHAMMER_C4", elapsed, seed,
                         noise_type, noise_level)
            all_results.append(r)
            msg = (f"  {label:20s} RIP_C4:    MAE={r['MAE']:.5f}")
            print(msg, flush=True)
            with open(logfile, "a") as f:
                f.write(msg + "\n")

            del all_H, all_loss

            # THUNDER R nrun=1
            if not args.skip_thunder:
                H_t, t_elapsed = run_thunder_r(X_noisy, seed, nrun=1, K=K)
                if H_t is not None:
                    r = evaluate(H_t, true_fracs, "THUNDER_R_nrun1",
                                 t_elapsed, seed, noise_type, noise_level)
                    all_results.append(r)
                    msg = (f"  {label:20s} THUNDER:   MAE={r['MAE']:.5f} "
                           f"({t_elapsed:.1f}s)")
                    print(msg, flush=True)
                    with open(logfile, "a") as f:
                        f.write(msg + "\n")

            pd.DataFrame(all_results).to_csv(outfile, index=False)
            gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}", flush=True)
    print("=== Summary ===", flush=True)
    for nt in df["noise_type"].unique():
        for nl in df[df.noise_type == nt]["noise_level"].unique():
            sub = df[(df.noise_type == nt) & (df.noise_level == nl)]
            for m in sub["method"].unique():
                vals = sub[sub.method == m]["MAE"]
                print(f"  {nt}_{nl} {m}: "
                      f"MAE={vals.mean():.5f}±{vals.std():.5f}")


if __name__ == "__main__":
    main()
