#!/usr/bin/env python3
"""Round 5 Final Test: seeds 20000-39000.

Runs frozen RIPHAMMER model (C3 consensus, 10 restarts) and
THUNDER R (nrun=1 and nrun=5) on 20 new test seeds.

Usage:
  python -I src/round5_final_test.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/final_test \
    --seeds 20000 21000 22000 ... 39000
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


def run_riphammer_c4(X_mix, distances, seed, n_runs=10, K=4):
    all_H, all_loss = _run_riphammer_multi(X_mix, distances, seed, n_runs, K)
    return consensus_C4_median(all_H, all_loss)


def run_thunder_r(X_mix, true_fracs, seed, nrun, K=4):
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


def evaluate(H, true_fracs, method_name, elapsed, seed):
    H_norm = normalize_H_colsum1(H)
    perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
    m = compute_full_metrics(H_norm.T, true_fracs, perm)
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
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(20000, 40000, 1000)))
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--skip-thunder", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "final_test.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed}", flush=True)

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # RIPHAMMER: run NMF restarts once, produce both C3 and C4
        t0 = time.time()
        all_H, all_loss = _run_riphammer_multi(
            X_mix, distances, seed, args.n_runs, K)
        nmf_elapsed = time.time() - t0

        H_c3 = consensus_C3(all_H, all_loss)
        r_c3 = evaluate(H_c3, true_fracs, "RIPHAMMER_C3", nmf_elapsed, seed)
        all_results.append(r_c3)
        print(f"  RIPHAMMER C3    : MAE={r_c3['MAE']:.5f} r={r_c3['mean_pearson_r']:.4f} "
              f"({nmf_elapsed:.1f}s)", flush=True)

        H_c4 = consensus_C4_median(all_H, all_loss)
        r_c4 = evaluate(H_c4, true_fracs, "RIPHAMMER_C4", nmf_elapsed, seed)
        all_results.append(r_c4)
        print(f"  RIPHAMMER C4    : MAE={r_c4['MAE']:.5f} r={r_c4['mean_pearson_r']:.4f} "
              f"({nmf_elapsed:.1f}s)", flush=True)

        del all_H, all_loss
        gc.collect()

        if not args.skip_thunder:
            # THUNDER R nrun=1
            H_t1, t1 = run_thunder_r(X_mix, true_fracs, seed, nrun=1, K=K)
            if H_t1 is not None:
                r = evaluate(H_t1, true_fracs, "THUNDER_R_nrun1", t1, seed)
                all_results.append(r)
                print(f"  THUNDER R nrun=1: MAE={r['MAE']:.5f} r={r['mean_pearson_r']:.4f} "
                      f"({t1:.1f}s)", flush=True)

            # THUNDER R nrun=5
            H_t5, t5 = run_thunder_r(X_mix, true_fracs, seed, nrun=5, K=K)
            if H_t5 is not None:
                r = evaluate(H_t5, true_fracs, "THUNDER_R_nrun5", t5, seed)
                all_results.append(r)
                print(f"  THUNDER R nrun=5: MAE={r['MAE']:.5f} r={r['mean_pearson_r']:.4f} "
                      f"({t5:.1f}s)", flush=True)

        pd.DataFrame(all_results).to_csv(outfile, index=False)
        gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}", flush=True)
    print("=== Summary ===", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)

    # Statistical tests
    from scipy import stats
    methods = df["method"].unique()
    for rip_name in ["RIPHAMMER_C3", "RIPHAMMER_C4"]:
        for thu_name in ["THUNDER_R_nrun1", "THUNDER_R_nrun5"]:
            if rip_name in methods and thu_name in methods:
                rip_df = df[df["method"] == rip_name].set_index("seed")
                thu_df = df[df["method"] == thu_name].set_index("seed")
                common = sorted(set(rip_df.index) & set(thu_df.index))
                if len(common) >= 5:
                    rip_maes = np.array([rip_df.loc[s, "MAE"] for s in common])
                    thu_maes = np.array([thu_df.loc[s, "MAE"] for s in common])
                    stat, p = stats.wilcoxon(rip_maes, thu_maes, alternative='less')
                    wins = int(np.sum(rip_maes < thu_maes))
                    d_vals = thu_maes - rip_maes
                    d = d_vals.mean() / d_vals.std() if d_vals.std() > 0 else 0
                    print(f"\n{rip_name} vs {thu_name} ({len(common)} paired seeds):")
                    print(f"  Wilcoxon (RIP < THU): stat={stat}, p={p:.6f}")
                    print(f"  Win rate: {wins}/{len(common)}")
                    print(f"  Cohen's d: {d:.3f}")


if __name__ == "__main__":
    main()
