#!/usr/bin/env python3
"""§6: Systematic computational benchmarking.

RIPHAMMER (single/multiband) vs StdNMF vs THUNDER
Vary: K, chromosomes (subset), resolution, number of samples.

Usage:
  python src/round2_benchmark.py \
    --sim-dir output/simulation_100000 \
    --outdir results/scalability \
    --seed 42
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import generate_mixtures

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
SCRATCHDIR = "/tmp/claude-1002/s/451074973018/scratchpad/benchmark_tmp"


def measure_riphammer(X, distances, K, seed, mode='single'):
    import riphammer
    import tracemalloc
    tracemalloc.start()
    t0 = time.time()
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=200, random_state=seed,
        mode=mode, normalize_h=True, normalize_bands=True,
    )
    model.fit(X, distances, verbose=False)
    elapsed = time.time() - t0
    _, peak_mb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak_mb / (1024 * 1024)


def measure_stdnmf(X, K, seed):
    from sklearn.decomposition import NMF
    import tracemalloc
    tracemalloc.start()
    t0 = time.time()
    model = NMF(n_components=K, init="random", random_state=seed, max_iter=200)
    model.fit_transform(np.maximum(X, 0))
    elapsed = time.time() - t0
    _, peak_mb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak_mb / (1024 * 1024)


def measure_thunder(X, feat_names, contact_types, K, nrun=1):
    os.makedirs(SCRATCHDIR, exist_ok=True)
    input_path = os.path.join(SCRATCHDIR, "bench_input.tsv")
    out_H = os.path.join(SCRATCHDIR, "bench_H.tsv")
    out_W = os.path.join(SCRATCHDIR, "bench_W.tsv")

    df = pd.DataFrame({"feature_name": feat_names, "contact_type": contact_types})
    for j in range(X.shape[1]):
        df[f"sample_{j}"] = X[:, j]
    df.to_csv(input_path, sep="\t", index=False)

    t0 = time.time()
    result = subprocess.run(
        [RSCRIPT, "src/run_thunder_generic.R", input_path, out_H, out_W,
         str(K), str(nrun)],
        capture_output=True, text=True, timeout=1800,
        cwd="/home/koki/dev/AIRE-experiments2",
    )
    elapsed = time.time() - t0

    for f in [input_path, out_H, out_W]:
        if os.path.exists(f):
            os.remove(f)

    return elapsed, 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-thunder", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    X_full = np.load(os.path.join(args.sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(args.sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])
    distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)

    thunder_input_df = pd.read_csv(
        os.path.join(args.sim_dir, "thunder_input.tsv"), sep="\t", usecols=[0, 1])
    feat_names = thunder_input_df.iloc[:, 0].values
    contact_types = thunder_input_df.iloc[:, 1].values

    K = 4
    X_pure = X_full[:, :K]

    all_rows = []

    # --- Vary number of features (by chromosome subset) ---
    print("=== Benchmark: Vary features (chromosome subsets) ===")
    for n_chr in [1, 3, 5, 10, 19]:
        chroms = [f"chr{i}" for i in range(1, n_chr + 1)]
        mask = feat_df["chrom"].isin(chroms)
        n_feat = mask.sum()
        X_sub = X_full[mask.values, :]
        d_sub = distances[mask.values]
        fn_sub = feat_names[:len(X_sub)] if len(feat_names) >= n_feat else feat_names[mask.values]
        ct_sub = contact_types[:len(X_sub)] if len(contact_types) >= n_feat else contact_types[mask.values]

        # Use same number of features for fair comparison
        if n_feat < K:
            continue

        X_mix, _ = generate_mixtures(X_sub[:, :K], 20, 1.0, rng)

        for method_name, fn in [
            ("RIPHAMMER_single", lambda X, d: measure_riphammer(X, d, K, args.seed, 'single')),
            ("RIPHAMMER_multi", lambda X, d: measure_riphammer(X, d, K, args.seed, 'multiband')),
            ("StdNMF", lambda X, d: measure_stdnmf(X, K, args.seed)),
        ]:
            elapsed, mem_mb = fn(X_mix, d_sub)
            all_rows.append({
                "vary": "n_features", "value": n_feat, "detail": f"{n_chr}chr",
                "method": method_name, "K": K, "M": 20,
                "time_s": elapsed, "peak_mem_mb": mem_mb,
            })
            print(f"  {n_chr}chr ({n_feat} feat): {method_name} = {elapsed:.2f}s, {mem_mb:.1f}MB")

        if not args.skip_thunder and n_feat <= 500000:
            fn_sub_safe = feat_names[mask.values] if mask.sum() == len(feat_names[mask.values]) else np.array([f"f_{i}" for i in range(n_feat)])
            ct_sub_safe = contact_types[mask.values] if mask.sum() == len(contact_types[mask.values]) else np.array(["cis"] * n_feat)
            elapsed, _ = measure_thunder(X_mix, fn_sub_safe, ct_sub_safe, K)
            all_rows.append({
                "vary": "n_features", "value": n_feat, "detail": f"{n_chr}chr",
                "method": "THUNDER", "K": K, "M": 20,
                "time_s": elapsed, "peak_mem_mb": 0,
            })
            print(f"  {n_chr}chr ({n_feat} feat): THUNDER = {elapsed:.2f}s")

    # --- Vary M (number of samples) ---
    print("\n=== Benchmark: Vary M (samples) ===")
    mask_5chr = feat_df["chrom"].isin([f"chr{i}" for i in range(1, 6)])
    X_5chr = X_full[mask_5chr.values, :]
    d_5chr = distances[mask_5chr.values]
    n_feat_5 = mask_5chr.sum()

    for M in [6, 10, 20, 40, 80]:
        X_mix, _ = generate_mixtures(X_5chr[:, :K], M, 1.0, rng)

        for method_name, fn in [
            ("RIPHAMMER_single", lambda X, d: measure_riphammer(X, d, K, args.seed, 'single')),
            ("StdNMF", lambda X, d: measure_stdnmf(X, K, args.seed)),
        ]:
            elapsed, mem_mb = fn(X_mix, d_5chr)
            all_rows.append({
                "vary": "M_samples", "value": M, "detail": f"5chr_{n_feat_5}feat",
                "method": method_name, "K": K, "M": M,
                "time_s": elapsed, "peak_mem_mb": mem_mb,
            })
            print(f"  M={M}: {method_name} = {elapsed:.2f}s")

    # --- Vary K ---
    print("\n=== Benchmark: Vary K ===")
    for K_test in [2, 4, 8, 16]:
        X_mix, _ = generate_mixtures(X_5chr[:, :K], 20, 1.0, rng)

        for method_name, fn in [
            ("RIPHAMMER_single", lambda X, d: measure_riphammer(X, d, K_test, args.seed, 'single')),
            ("StdNMF", lambda X, d: measure_stdnmf(X, K_test, args.seed)),
        ]:
            elapsed, mem_mb = fn(X_mix, d_5chr)
            all_rows.append({
                "vary": "K", "value": K_test, "detail": f"5chr_{n_feat_5}feat",
                "method": method_name, "K": K_test, "M": 20,
                "time_s": elapsed, "peak_mem_mb": mem_mb,
            })
            print(f"  K={K_test}: {method_name} = {elapsed:.2f}s")

    df = pd.DataFrame(all_rows)
    outpath = os.path.join(args.outdir, "benchmark_results.csv")
    df.to_csv(outpath, index=False)
    print(f"\n[saved] {outpath}")


if __name__ == "__main__":
    main()
