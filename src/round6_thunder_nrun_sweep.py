#!/usr/bin/env python3
"""Round 6 Section 2.2: THUNDER R nrun sweep.

Sweep nrun = 1, 5, 10, 20, 30, 50, 100, 200 to characterize
THUNDER accuracy as a function of random restarts.

Phase 1: chr19 only (fast, ~minutes per nrun)
Phase 2: full genome (slow, ~hours for high nrun)

Usage:
  python -I src/round6_thunder_nrun_sweep.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/thunder_nrun_sweep \
    --phase chr19 \
    --seeds 5000 6000 7000 8000 9000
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
TMPDIR = "/tmp/round6_thunder_nrun_sweep_tmp"

NRUN_VALUES = [1, 5, 10, 20, 30, 50, 100, 200]


def load_simulation(sim_dir, chr_filter=None):
    X_bulk = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(sim_dir, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"],
    )
    cells = pd.read_csv(
        os.path.join(sim_dir, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"],
    )

    if chr_filter is not None:
        mask = features["chr"] == chr_filter
        X_bulk = X_bulk[mask.values]
        features = features[mask].reset_index(drop=True)
        print(f"  Filtered to {chr_filter}: {X_bulk.shape[0]} features", flush=True)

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
                  logdir, timeout=43200):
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

    log_entry = {"tag": tag, "nrun": nrun, "r_seed": r_seed}

    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=timeout)
        log_entry["returncode"] = result.returncode
        log_entry["stderr_tail"] = result.stderr[-500:] if result.stderr else ""

        if result.returncode != 0:
            log_entry["status"] = "FAILED"
            with open(os.path.join(logdir, f"{tag}.json"), "w") as f:
                json.dump(log_entry, f, indent=2)
            raise RuntimeError(f"THUNDER R failed: exit {result.returncode}")

    except subprocess.TimeoutExpired:
        log_entry["status"] = "TIMEOUT"
        with open(os.path.join(logdir, f"{tag}.json"), "w") as f:
            json.dump(log_entry, f, indent=2)
        raise RuntimeError(f"THUNDER R timed out")

    log_entry["status"] = "SUCCESS"
    with open(os.path.join(logdir, f"{tag}.json"), "w") as f:
        json.dump(log_entry, f, indent=2)

    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T

    for fp in [input_path, output_H, output_W]:
        if os.path.exists(fp):
            os.remove(fp)

    return H


def evaluate(H_est, true_fracs, method_name, elapsed, seed):
    H_norm = normalize_H_colsum1(H_est)
    perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
    m = compute_full_metrics(H_norm.T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed, "nrun": int(method_name.split("nrun")[1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--phase", default="chr19", choices=["chr19", "fullgenome"])
    parser.add_argument("--nruns", nargs="+", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    nrun_values = args.nruns if args.nruns else NRUN_VALUES
    chr_filter = "chr19" if args.phase == "chr19" else None
    timeout = 21600 if args.phase == "chr19" else 43200

    os.makedirs(args.outdir, exist_ok=True)
    logdir = os.path.join(args.outdir, "logs")
    os.makedirs(logdir, exist_ok=True)

    X_pure, feature_names, contact_types = load_simulation(
        args.sim_dir, chr_filter=chr_filter)
    K = X_pure.shape[1]
    print(f"Phase: {args.phase}", flush=True)
    print(f"Features: {X_pure.shape[0]}, K={K}", flush=True)
    print(f"nrun values: {nrun_values}", flush=True)
    print(f"Seeds: {args.seeds}", flush=True)

    outfile = os.path.join(args.outdir, f"thunder_nrun_sweep_{args.phase}.csv")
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
        print(f"\n{'='*60}\nSeed {seed}", flush=True)

        for nrun in nrun_values:
            method_name = f"THUNDER_R_nrun{nrun}"
            if (method_name, seed) in done_keys:
                print(f"  nrun={nrun:>3d} already done, skipping", flush=True)
                continue

            r_seed = seed + nrun * 1000
            print(f"  nrun={nrun:>3d} (r_seed={r_seed})...", flush=True)
            t0 = time.time()
            try:
                H_tr = run_thunder_r(
                    X_mix, feature_names, contact_types,
                    K, nrun, r_seed,
                    f"{args.phase}_s{seed}_n{nrun}", logdir,
                    timeout=timeout,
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
                    "nrun": nrun,
                })
                print(f"    Error: {e}", flush=True)

            pd.DataFrame(all_results).to_csv(outfile, index=False)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\nSaved {len(df)} rows to {outfile}", flush=True)

    valid = df.dropna(subset=["MAE"])
    if len(valid) > 0:
        summary = valid.groupby("nrun").agg(
            n=("MAE", "count"),
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
            time_mean=("elapsed_seconds", "mean"),
        ).sort_index()
        print(f"\n{'='*60}\nSummary by nrun:", flush=True)
        print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
