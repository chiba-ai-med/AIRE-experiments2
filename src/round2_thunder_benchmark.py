#!/usr/bin/env python3
"""§6 supplement: THUNDER benchmark for computational comparison.

Runs THUNDER via R subprocess on subsets of data to measure time/memory,
appends results to benchmark_results.csv.

Usage:
  python -I src/round2_thunder_benchmark.py \
    --sim-dir output/simulation_100000 \
    --outdir results/scalability \
    --r-script src/run_thunder_generic.R
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
import resource

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import generate_mixtures

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"


def run_thunder_benchmark(X_mix, feat_df, K, nrun, tmpdir, r_script):
    os.makedirs(tmpdir, exist_ok=True)
    input_tsv = os.path.join(tmpdir, "input.tsv")
    output_h = os.path.join(tmpdir, "output_H.tsv")
    output_w = os.path.join(tmpdir, "output_W.tsv")

    df_out = feat_df.copy()
    df_out.columns = ["chrom", "bin_i", "bin_j"]
    df_out["feature_name"] = df_out["chrom"] + "_" + df_out["bin_i"].astype(str) + "_" + df_out["bin_j"].astype(str)
    df_out["contact_type"] = "cis"
    for j in range(X_mix.shape[1]):
        df_out[f"mix_{j}"] = X_mix[:, j]
    cols = ["feature_name", "contact_type"] + [f"mix_{j}" for j in range(X_mix.shape[1])]
    df_out[cols].to_csv(input_tsv, sep="\t", index=False)

    t0 = time.time()
    result = subprocess.run(
        [RSCRIPT, r_script, input_tsv, output_h, output_w, str(K), str(nrun)],
        capture_output=True, text=True, timeout=7200
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"  THUNDER failed: {result.stderr[:200]}")
        return elapsed, -1

    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    mem_mb = ru.ru_maxrss / 1024

    for f in [input_tsv, output_h, output_w]:
        if os.path.exists(f):
            os.remove(f)

    return elapsed, mem_mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--r-script", default="src/run_thunder_generic.R")
    parser.add_argument("--nrun", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    X_full = np.load(os.path.join(args.sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(args.sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])
    K = 4
    X_pure = X_full[:, :K]
    rng = np.random.RandomState(42)
    X_mix, _ = generate_mixtures(X_pure, 20, 1.0, rng)

    tmpdir = os.path.join(args.outdir, "thunder_tmp")
    rows = []

    chroms = sorted(feat_df["chrom"].unique())
    for n_chr in [1, 5, 19]:
        sel_chroms = chroms[:n_chr]
        mask = feat_df["chrom"].isin(sel_chroms)
        n_feat = mask.sum()
        detail = f"{n_chr}chr"

        print(f"THUNDER: {n_chr} chr ({n_feat} features, nrun={args.nrun})...")
        elapsed, mem = run_thunder_benchmark(
            X_mix[mask], feat_df[mask].reset_index(drop=True),
            K, args.nrun, tmpdir, args.r_script
        )
        print(f"  Time: {elapsed:.1f}s, Memory: {mem:.0f}MB")
        rows.append({
            "vary": "n_features", "value": n_feat, "detail": detail,
            "method": "THUNDER", "K": K, "M": 20,
            "time_s": elapsed, "peak_mem_mb": mem
        })

    df_new = pd.DataFrame(rows)
    bench_path = os.path.join(args.outdir, "benchmark_results.csv")
    if os.path.exists(bench_path):
        df_old = pd.read_csv(bench_path)
        df_old = df_old[df_old["method"] != "THUNDER"]
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all.to_csv(bench_path, index=False)
    print(f"\n[saved] {bench_path}")
    print(df_new.to_string(index=False))


if __name__ == "__main__":
    main()
