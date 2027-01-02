#!/usr/bin/env python3
"""Round 6 Section 11: Noise Robustness — THUNDER R comparison.

Runs THUNDER R (nrun=1 and nrun=5) under the same noise conditions as
Round 5 RIPHAMMER noise robustness. Also adds RIPHAMMER C4 (median consensus)
which was not saved in the Round 5 results.

Usage:
  python -I src/round6_noise_thunder.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/noise_robustness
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

PURE_TYPES = ["CD4_SP_thymocyte", "DN_thymocyte",
              "DP_thymocyte", "Mature_Treg_GFP"]
RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"

NOISE_CONFIGS = [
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
    feature_names = features.apply(
        lambda r: f"{r['chr']}_{r['bin_i']}_{r['bin_j']}", axis=1
    ).values
    contact_types = np.array(["intra"] * len(features))
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in PURE_TYPES]
    return X_bulk[:, pure_idx], feature_names, contact_types


def add_poisson_noise(X, scale, rng):
    rates = np.maximum(X * scale, 0)
    noisy = rng.poisson(rates).astype(float) / scale
    return noisy


def add_gaussian_noise(X, snr_db, rng):
    signal_power = np.mean(X ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = rng.normal(0, np.sqrt(noise_power), X.shape)
    return np.maximum(X + noise, 0)


def add_zero_inflation(X, dropout_rate, rng):
    mask = rng.random(X.shape) > dropout_rate
    return X * mask


def apply_noise(X_mix, noise_type, noise_level, seed):
    rng_noise = np.random.RandomState(seed + 42)
    if noise_type == "none":
        return X_mix.copy()
    elif noise_type == "poisson":
        return add_poisson_noise(X_mix, noise_level, rng_noise)
    elif noise_type == "gaussian":
        return add_gaussian_noise(X_mix, noise_level, rng_noise)
    elif noise_type == "zero_inflation":
        return add_zero_inflation(X_mix, noise_level, rng_noise)


def evaluate(H, true_fracs):
    H_norm = normalize_H_colsum1(H)
    perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
    return compute_full_metrics(H_norm.T, true_fracs, perm)


TMPDIR = "/tmp/round6_noise_thunder_tmp"


def run_thunder_r(X_mix, feature_names, contact_types, seed, nrun=1, K=4,
                  tag=""):
    os.makedirs(TMPDIR, exist_ok=True)
    prefix = f"thunder_{tag}_"
    X_path = os.path.join(TMPDIR, f"{prefix}input.tsv")
    H_path = os.path.join(TMPDIR, f"{prefix}H.tsv")
    W_path = os.path.join(TMPDIR, f"{prefix}W.tsv")

    df = pd.DataFrame(X_mix)
    df.columns = [f"sample_{i}" for i in range(X_mix.shape[1])]
    df.insert(0, "feature_name", feature_names)
    df.insert(1, "contact_type", contact_types)
    df.to_csv(X_path, sep="\t", index=False)

    r_script_path = os.path.join(
        os.path.dirname(__file__), "round6_run_thunder_r.R")

    t0 = time.time()
    proc = subprocess.run(
        [RSCRIPT, r_script_path, X_path, H_path, W_path,
         str(K), str(nrun), str(seed)],
        capture_output=True, text=True, timeout=14400,
    )
    elapsed = time.time() - t0

    if proc.returncode != 0:
        print(f"    THUNDER FAILED (exit {proc.returncode})", flush=True)
        if proc.stderr:
            lines = proc.stderr.strip().split("\n")
            for line in lines[-5:]:
                print(f"      {line}", flush=True)
        return None, elapsed

    H_df = pd.read_csv(H_path, sep="\t", index_col=0)
    return H_df.values.T, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--nruns", nargs="+", type=int, default=[1, 5])
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, feature_names, contact_types = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    outfile = os.path.join(args.outdir, "noise_thunder.csv")
    existing = set()
    if os.path.exists(outfile):
        df_existing = pd.read_csv(outfile)
        for _, row in df_existing.iterrows():
            existing.add((row["method"], int(row["seed"]),
                          row["noise_type"], float(row["noise_level"])))
        print(f"Resuming: {len(existing)} existing rows", flush=True)

    all_results = []
    if os.path.exists(outfile):
        all_results = pd.read_csv(outfile).to_dict("records")

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}", flush=True)

        rng_mix = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha,
                                              rng_mix)

        for noise_type, noise_level in NOISE_CONFIGS:
            X_noisy = apply_noise(X_mix, noise_type, noise_level, seed)
            label = f"{noise_type}_{noise_level}" if noise_type != "none" \
                else "none"

            for nrun in args.nruns:
                method = f"THUNDER_R_nrun{nrun}"
                key = (method, seed, noise_type, float(noise_level))
                if key in existing:
                    print(f"  {label:20s} {method}: SKIP (exists)", flush=True)
                    continue

                tag = f"s{seed}_n{nrun}_{noise_type}_{noise_level}"
                H_t, elapsed = run_thunder_r(
                    X_noisy, feature_names, contact_types, seed,
                    nrun=nrun, K=K, tag=tag)
                if H_t is not None:
                    m = evaluate(H_t, true_fracs)
                    row = {
                        "method": method, "seed": seed,
                        "noise_type": noise_type,
                        "noise_level": noise_level,
                        "MAE": m["MAE"], "RMSE": m["RMSE"],
                        "mean_pearson_r": m["mean_pearson_r"],
                        "elapsed_seconds": elapsed,
                    }
                    all_results.append(row)
                    existing.add(key)
                    pd.DataFrame(all_results).to_csv(outfile, index=False)
                    print(f"  {label:20s} {method}: MAE={m['MAE']:.5f} "
                          f"r={m['mean_pearson_r']:.4f} ({elapsed:.1f}s)",
                          flush=True)
                else:
                    row = {
                        "method": method, "seed": seed,
                        "noise_type": noise_type,
                        "noise_level": noise_level,
                        "MAE": np.nan, "RMSE": np.nan,
                        "mean_pearson_r": np.nan,
                        "elapsed_seconds": elapsed,
                    }
                    all_results.append(row)
                    existing.add(key)
                    pd.DataFrame(all_results).to_csv(outfile, index=False)

                gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}", flush=True)
    print("=== Summary ===", flush=True)
    for method in df["method"].unique():
        for nt in df["noise_type"].unique():
            for nl in df[df.noise_type == nt]["noise_level"].unique():
                sub = df[(df.method == method) &
                         (df.noise_type == nt) & (df.noise_level == nl)]
                vals = sub["MAE"].dropna()
                if len(vals) > 0:
                    print(f"  {nt}_{nl} {method}: "
                          f"MAE={vals.mean():.5f}±{vals.std():.5f}")


if __name__ == "__main__":
    main()
