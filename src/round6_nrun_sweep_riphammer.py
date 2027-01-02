#!/usr/bin/env python3
"""Round 6: RIPHAMMER n_runs sweep to characterize accuracy vs restart count.

Sweep n_runs = 5, 10, 20, 30, 50, 100 on dev seeds with C3 and C4 consensus.

Usage:
  python -I src/round6_nrun_sweep_riphammer.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/riphammer_nrun_sweep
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF

PURE_TYPES = ["CD4_SP_thymocyte", "DN_thymocyte",
              "DP_thymocyte", "Mature_Treg_GFP"]

NRUN_VALUES = [5, 10, 20, 30, 50, 100]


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


def consensus_trimmed(all_H, all_loss, trim_frac=0.1):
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


def consensus_median(all_H, all_loss):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    return np.maximum(np.median(stacked, axis=0), 0)


def evaluate(H, true_fracs, method_name, elapsed, seed, n_runs):
    H_norm = normalize_H_colsum1(H)
    perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
    m = compute_full_metrics(H_norm.T, true_fracs, perm)
    return {
        "method": method_name, "seed": seed, "n_runs": n_runs,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "elapsed_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--nruns", nargs="+", type=int, default=None)
    args = parser.parse_args()

    nrun_values = args.nruns if args.nruns else NRUN_VALUES
    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)
    print(f"n_runs values: {nrun_values}", flush=True)

    outfile = os.path.join(args.outdir, "riphammer_nrun_sweep.csv")
    all_results = []
    if os.path.exists(outfile):
        existing = pd.read_csv(outfile)
        all_results = existing.to_dict("records")
        done_keys = set(zip(existing["method"], existing["seed"],
                            existing["n_runs"].astype(int)))
        print(f"Resuming: {len(all_results)} existing results", flush=True)
    else:
        done_keys = set()

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        for n_runs in nrun_values:
            for consensus_type in ["C3", "C4"]:
                method_name = f"RIP_{consensus_type}_n{n_runs}"
                if (method_name, seed, n_runs) in done_keys:
                    print(f"  {method_name} already done", flush=True)
                    continue

            # Run all restarts for this n_runs
            if any((f"RIP_C3_n{n_runs}", seed, n_runs) not in done_keys
                   or (f"RIP_C4_n{n_runs}", seed, n_runs) not in done_keys
                   for _ in [None]):
                print(f"  n_runs={n_runs}...", flush=True)
                t0 = time.time()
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
                elapsed = time.time() - t0

                H_c3 = consensus_trimmed(all_H, all_loss)
                H_c4 = consensus_median(all_H, all_loss)

                r_c3 = evaluate(H_c3, true_fracs, f"RIP_C3_n{n_runs}",
                                elapsed, seed, n_runs)
                r_c4 = evaluate(H_c4, true_fracs, f"RIP_C4_n{n_runs}",
                                elapsed, seed, n_runs)
                all_results.extend([r_c3, r_c4])
                print(f"    C3: MAE={r_c3['MAE']:.5f}, C4: MAE={r_c4['MAE']:.5f} "
                      f"({elapsed:.1f}s)", flush=True)

                del all_H, all_loss
                gc.collect()

            pd.DataFrame(all_results).to_csv(outfile, index=False)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}\n=== Summary ===", flush=True)
    summary = df.groupby(["n_runs", "method"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
