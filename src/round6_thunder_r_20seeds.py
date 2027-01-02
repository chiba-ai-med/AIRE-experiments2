#!/usr/bin/env python3
"""Round 6: THUNDER R on Round 5 additional 20 seeds (20000-39000).

Fixed vs Round 5:
- R random seed explicitly set (seed argument passed to R)
- Failures saved with stderr, exit code, and reason
- Timeout increased to 6 hours per run

Usage:
  python -I src/round6_thunder_r_20seeds.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/thunder_r_20seeds \
    --nruns 1 5
"""
import argparse
import json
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
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "round6_run_thunder_r.R")
TMPDIR = "/tmp/round6_thunder_r_20s_tmp"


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
    pure_types = [
        "CD4_SP_thymocyte", "DN_thymocyte",
        "DP_thymocyte", "Mature_Treg_GFP",
    ]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], feature_names, contact_types


def run_thunder_r(X_mix, feature_names, contact_types, K, nrun, r_seed, tag,
                  logdir):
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
           str(K), str(nrun), str(r_seed)]

    log_entry = {
        "tag": tag, "nrun": nrun, "r_seed": r_seed,
        "command": " ".join(cmd),
    }

    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=21600)
        log_entry["returncode"] = result.returncode
        log_entry["stdout_tail"] = result.stdout[-500:] if result.stdout else ""
        log_entry["stderr_tail"] = result.stderr[-500:] if result.stderr else ""

        if result.returncode != 0:
            log_entry["status"] = "FAILED"
            log_entry["reason"] = f"R exit code {result.returncode}"
            with open(os.path.join(logdir, f"{tag}.json"), "w") as f:
                json.dump(log_entry, f, indent=2)
            print(f"    FAILED: exit code {result.returncode}", flush=True)
            print(f"    stderr: {result.stderr[-200:]}", flush=True)
            raise RuntimeError(f"THUNDER R failed: {result.stderr[-200:]}")

    except subprocess.TimeoutExpired:
        log_entry["status"] = "TIMEOUT"
        log_entry["reason"] = "Exceeded 6h timeout"
        with open(os.path.join(logdir, f"{tag}.json"), "w") as f:
            json.dump(log_entry, f, indent=2)
        print(f"    TIMEOUT after 6h", flush=True)
        raise RuntimeError(f"THUNDER R timed out after 6h")

    log_entry["status"] = "SUCCESS"
    with open(os.path.join(logdir, f"{tag}.json"), "w") as f:
        json.dump(log_entry, f, indent=2)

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
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    if args.seeds is None:
        args.seeds = list(range(20000, 40000, 1000))

    os.makedirs(args.outdir, exist_ok=True)
    logdir = os.path.join(args.outdir, "logs")
    os.makedirs(logdir, exist_ok=True)

    X_pure, feature_names, contact_types = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)
    print(f"Seeds: {args.seeds}", flush=True)
    print(f"nruns: {args.nruns}", flush=True)

    outfile = os.path.join(args.outdir, "thunder_r_20seeds.csv")
    all_results = []
    if os.path.exists(outfile):
        existing = pd.read_csv(outfile)
        all_results = existing.to_dict("records")
        done_keys = set(zip(existing["method"], existing["seed"]))
        print(f"Resuming: {len(all_results)} existing results", flush=True)
    else:
        done_keys = set()

    for seed in args.seeds:
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)
        print(f"\nSeed {seed}", flush=True)

        for nrun in args.nruns:
            method_name = f"THUNDER_R_nrun{nrun}"
            if (method_name, seed) in done_keys:
                print(f"  {method_name} already done, skipping", flush=True)
                continue

            print(f"  THUNDER R nrun={nrun}...", flush=True)
            r_seed = seed + nrun * 1000
            t0 = time.time()
            try:
                H_tr = run_thunder_r(
                    X_mix, feature_names, contact_types,
                    K, nrun, r_seed, f"s{seed}_n{nrun}", logdir,
                )
                elapsed = time.time() - t0
                r = evaluate(H_tr, true_fracs, method_name, elapsed, seed)
                all_results.append(r)
                print(f"    MAE={r['MAE']:.5f} r={r['mean_pearson_r']:.5f} "
                      f"({elapsed:.1f}s)", flush=True)
            except RuntimeError as e:
                elapsed = time.time() - t0
                all_results.append({
                    "method": method_name, "seed": seed,
                    "MAE": np.nan, "RMSE": np.nan,
                    "mean_pearson_r": np.nan,
                    "elapsed_seconds": elapsed,
                })
                print(f"    Error: {e}", flush=True)

            df = pd.DataFrame(all_results)
            df.to_csv(outfile, index=False)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\nSaved {len(df)} rows to {outfile}", flush=True)

    valid = df.dropna(subset=["MAE"])
    if len(valid) > 0:
        summary = valid.groupby("method").agg(
            n=("MAE", "count"),
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
            time_mean=("elapsed_seconds", "mean"),
        ).sort_values("MAE_mean")
        print("\nSummary:")
        print(summary.to_string())


if __name__ == "__main__":
    main()
