#!/usr/bin/env python3
"""Round 4: THUNDER R full-genome benchmark.

Runs official THUNDER R (nrun=1 and nrun=5) on full genome validation seeds
to provide a fair comparison baseline.

Usage:
  python -I src/round4_thunder_r_fullgenome.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round4/thunder_r_fullgenome
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/round4_thunder_r_fg_tmp"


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
    feature_names = features.apply(
        lambda r: f"{r['chr']}_{r['bin_i']}_{r['bin_j']}", axis=1
    ).values
    contact_types = np.array(["intra"] * len(features))
    pure_types = [
        "CD4_SP_thymocyte", "DN_thymocyte",
        "DP_thymocyte", "Mature_Treg_GFP",
    ]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances, feature_names, contact_types


def run_thunder_r(X_mix, feature_names, contact_types, K, nrun, tag):
    os.makedirs(TMPDIR, exist_ok=True)
    prefix = f"thunder_{tag}_"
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
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        print(f"    THUNDER R stderr: {result.stderr[:200]}", flush=True)
        return None
    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T
    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--nruns", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances, feature_names, contact_types = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "thunder_r_fullgenome.csv")

    for seed in args.seeds:
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)
        print(f"\nSeed {seed}", flush=True)

        for nrun in args.nruns:
            print(f"  THUNDER R nrun={nrun}...", flush=True)
            t0 = time.time()
            H_tr = run_thunder_r(X_mix, feature_names, contact_types,
                                 K, nrun, f"s{seed}_n{nrun}")
            elapsed = time.time() - t0
            if H_tr is not None:
                r = evaluate(H_tr, true_fracs,
                             f"THUNDER_R_nrun{nrun}", elapsed, seed)
                all_results.append(r)
                print(f"    MAE={r['MAE']:.5f} r={r['mean_pearson_r']:.5f} "
                      f"({elapsed:.1f}s)", flush=True)
            else:
                all_results.append({
                    "method": f"THUNDER_R_nrun{nrun}", "seed": seed,
                    "MAE": np.nan, "RMSE": np.nan,
                    "mean_pearson_r": np.nan, "elapsed_seconds": elapsed,
                })
                print(f"    FAILED ({elapsed:.1f}s)", flush=True)

            df = pd.DataFrame(all_results)
            df.to_csv(outfile, index=False)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\nSaved {len(df)} rows to {outfile}", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print("\nSummary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
