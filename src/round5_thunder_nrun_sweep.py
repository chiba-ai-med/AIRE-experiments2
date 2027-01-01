#!/usr/bin/env python3
"""Round 5 Section 9: THUNDER R nrun sweep on chr19.

Tests THUNDER R with varying nrun values to understand convergence.
Uses chr19 only for speed (30k features vs 1.2M full genome).

nrun values: 1, 5, 10, 20, 30, 50
Seeds: 5000, 6000, 7000

Usage:
  python -I src/round5_thunder_nrun_sweep.py
"""
import os
import sys
import time
import subprocess

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "4")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)

SIMDIR = "output/simulation_100000"
OUTDIR = "results/round5/thunder_nrun_sweep"
RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_thunder_generic.R")
TMPDIR = "/tmp/round5_thunder_sweep_tmp"
K = 4
M = 20
ALPHA = 1.0


def load_simulation_chr19():
    X_bulk = np.load(os.path.join(SIMDIR, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(SIMDIR, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"],
    )
    cells = pd.read_csv(
        os.path.join(SIMDIR, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"],
    )

    chr19_mask = features["chr"] == "chr19"
    X_chr19 = X_bulk[chr19_mask.values]
    feat_chr19 = features[chr19_mask].reset_index(drop=True)
    distances = (feat_chr19["bin_j"] - feat_chr19["bin_i"]).values
    feature_names = feat_chr19.apply(
        lambda r: f"{r['chr']}_{r['bin_i']}_{r['bin_j']}", axis=1
    ).values
    contact_types = np.array(["intra"] * len(feat_chr19))

    pure_types = [
        "CD4_SP_thymocyte", "DN_thymocyte",
        "DP_thymocyte", "Mature_Treg_GFP",
    ]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_chr19[:, pure_idx], distances, feature_names, contact_types


def run_thunder_r(X_mix, feature_names, contact_types, K, nrun, tag=""):
    os.makedirs(TMPDIR, exist_ok=True)
    prefix = f"sweep_{tag}_"
    input_path = os.path.join(TMPDIR, f"{prefix}input.tsv")
    output_H = os.path.join(TMPDIR, f"{prefix}H.tsv")
    output_W = os.path.join(TMPDIR, f"{prefix}W.tsv")

    df = pd.DataFrame(X_mix)
    df.columns = [f"sample_{i}" for i in range(X_mix.shape[1])]
    df.insert(0, "feature_name", feature_names)
    df.insert(1, "contact_type", contact_types)
    df.to_csv(input_path, sep="\t", index=False)

    cmd = [RSCRIPT, THUNDER_SCRIPT, input_path, output_H, output_W,
           str(K), str(nrun)]
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"  THUNDER R failed: {result.stderr[:200]}", flush=True)
        return None, elapsed

    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T

    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)

    return H, elapsed


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    print("Loading chr19 simulation data...", flush=True)
    X_pure, distances, feature_names, contact_types = load_simulation_chr19()
    print(f"  {X_pure.shape[0]} features, K={K}", flush=True)

    seeds = [5000, 6000, 7000]
    nrun_values = [1, 5, 10, 20, 30, 50]

    all_results = []
    outfile = os.path.join(OUTDIR, "thunder_nrun_sweep.csv")

    for seed in seeds:
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, M, ALPHA, rng)

        for nrun in nrun_values:
            tag = f"s{seed}_n{nrun}"
            print(f"\nSeed {seed}, nrun={nrun}...", flush=True)

            H, elapsed = run_thunder_r(
                X_mix, feature_names, contact_types, K, nrun, tag
            )

            if H is not None:
                H_norm = normalize_H_colsum1(H)
                perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
                metrics = compute_full_metrics(H_norm.T, true_fracs, perm)

                row = {
                    "seed": seed, "nrun": nrun,
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "mean_pearson_r": metrics["mean_pearson_r"],
                    "elapsed_seconds": elapsed,
                }
                print(f"  MAE={metrics['MAE']:.5f}, r={metrics['mean_pearson_r']:.5f}, "
                      f"time={elapsed:.1f}s", flush=True)
            else:
                row = {
                    "seed": seed, "nrun": nrun,
                    "MAE": np.nan, "RMSE": np.nan,
                    "mean_pearson_r": np.nan,
                    "elapsed_seconds": elapsed,
                }
                print(f"  FAILED, time={elapsed:.1f}s", flush=True)

            all_results.append(row)
            pd.DataFrame(all_results).to_csv(outfile, index=False)

    print(f"\nAll results saved to {outfile}", flush=True)

    # Summary
    df = pd.DataFrame(all_results)
    summary = df.groupby("nrun").agg(
        mean_MAE=("MAE", "mean"),
        std_MAE=("MAE", "std"),
        mean_time=("elapsed_seconds", "mean"),
    )
    print("\n=== Summary ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
