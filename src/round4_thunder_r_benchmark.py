#!/usr/bin/env python3
"""Round 4: THUNDER R benchmark on chr19.

Runs official THUNDER R with various nrun values to get baseline accuracy.
Separate from screening because THUNDER R is much slower.

Usage:
  python -I src/round4_thunder_r_benchmark.py --sim-dir output/simulation_100000 \
    --outdir results/round4/screening_v2 --n-repeats 5 --nruns 1,30
"""
import argparse
import os
import sys
import time
import subprocess

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures
)

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/round4_thunder_r_bench"


def load_simulation_chr(sim_dir, chromosomes):
    X_bulk = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(sim_dir, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"]
    )
    cells = pd.read_csv(
        os.path.join(sim_dir, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"]
    )
    if chromosomes is not None:
        mask = features["chr"].isin(chromosomes)
        X_bulk = X_bulk[mask]
        features = features[mask].reset_index(drop=True)
    distances = (features["bin_j"] - features["bin_i"]).values
    feature_names = features.apply(
        lambda r: f"{r['chr']}_{r['bin_i']}_{r['bin_j']}", axis=1).values
    contact_types = np.array(["intra"] * len(features))
    pure_types = ["CD4_SP_thymocyte", "DN_thymocyte",
                  "DP_thymocyte", "Mature_Treg_GFP"]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances, feature_names, contact_types


def run_thunder_r(X_mix, feature_names, contact_types, K, nrun=1, tag=""):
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
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
    if result.returncode != 0:
        print(f"    THUNDER R FAILED: {result.stderr[:200]}", flush=True)
        return None
    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T
    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H


def evaluate(H_est, true_fracs, method_name, elapsed, rep):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    perm_mae = hungarian_match_mae(H_T, true_fracs)
    mae2 = compute_full_metrics(H_T, true_fracs, perm_mae)["MAE"]
    return {
        "method": method_name, "repeat": rep,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "mean_spearman_rho": m["mean_spearman_rho"],
        "MAE_by_mae_perm": mae2, "elapsed_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--chromosomes", nargs="+", default=["chr19"])
    parser.add_argument("--nruns", type=str, default="1,30",
                        help="Comma-separated nrun values for THUNDER R")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    nrun_values = [int(x) for x in args.nruns.split(",")]

    chrom_str = "+".join(args.chromosomes)
    print(f"Loading simulation data ({chrom_str})...", flush=True)
    X_pure, distances, feature_names, contact_types = \
        load_simulation_chr(args.sim_dir, args.chromosomes)
    K = X_pure.shape[1]
    print(f"  {X_pure.shape[0]} features, K={K}, M={args.M}", flush=True)
    print(f"  nrun values: {nrun_values}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, f"thunder_r_benchmark_{chrom_str}.csv")

    for rep in range(args.n_repeats):
        print(f"\n{'='*60}")
        print(f"Repeat {rep}/{args.n_repeats}")
        print(f"{'='*60}", flush=True)
        rng = np.random.RandomState(rep * 1000 + 42)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        for nrun in nrun_values:
            print(f"  Running THUNDER R (nrun={nrun})...", flush=True)
            t0 = time.time()
            H = run_thunder_r(X_mix, feature_names, contact_types, K,
                              nrun=nrun, tag=f"r{rep}_n{nrun}")
            elapsed = time.time() - t0
            if H is not None:
                r = evaluate(H, true_fracs, f"THUNDER_R_nrun{nrun}",
                             elapsed, rep)
                all_results.append(r)
                print(f"    MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f} "
                      f"({elapsed:.1f}s)", flush=True)
            else:
                print(f"    FAILED ({elapsed:.1f}s)", flush=True)

        df = pd.DataFrame(all_results)
        df.to_csv(outfile, index=False)
        print(f"  Saved {len(all_results)} results", flush=True)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\nFinal: {len(df)} results saved to {outfile}")
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print("\nSummary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
