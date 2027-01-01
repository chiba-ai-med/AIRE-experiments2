#!/usr/bin/env python3
"""Round 5 Section 8: Multi-Model Ensemble.

Combines H matrices from different model configurations:
  - Config A: TwoStageNMF bw=5 Frob→KL (default)
  - Config B: TwoStageNMF bw=10 Frob→KL
  - Config C: BetaMultibandNMF KL bw=5 (single-stage)
  - Config D: TwoStageNMF bw=5 KL→KL

Each config runs with C3 consensus (n_runs restarts).
Ensemble: average H across configs (after Hungarian matching).

Usage:
  python -I src/round5_multi_ensemble.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/multi_ensemble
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
from experimental.beta_nmf import BetaMultibandNMF

PURE_TYPES = ["CD4_SP_thymocyte", "DN_thymocyte",
              "DP_thymocyte", "Mature_Treg_GFP"]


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


def match_H_to_ref_list(H_list, ref_idx):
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


def consensus_H_trimmed(all_H, all_loss, trim_frac=0.1):
    best_idx = int(np.argmin(all_loss))
    matched = match_H_to_ref_list(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    n = stacked.shape[0]
    trim_n = max(1, int(n * trim_frac))
    sorted_stack = np.sort(stacked, axis=0)
    trimmed = sorted_stack[trim_n:n - trim_n]
    if trimmed.shape[0] == 0:
        trimmed = sorted_stack
    return np.maximum(np.mean(trimmed, axis=0), 0)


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


CONFIGS = {
    "A_bw5_FrobKL": dict(
        cls="TwoStage", stage1_beta=2.0, stage2_beta=1.0,
        bandwidth=5, fs_fraction=0.15,
    ),
    "B_bw10_FrobKL": dict(
        cls="TwoStage", stage1_beta=2.0, stage2_beta=1.0,
        bandwidth=10, fs_fraction=0.15,
    ),
    "C_KL_bw5_single": dict(
        cls="Single", beta=1.0, bandwidth=5,
    ),
    "D_bw5_KLKL": dict(
        cls="TwoStage", stage1_beta=1.0, stage2_beta=1.0,
        bandwidth=5, fs_fraction=0.15,
    ),
}


def run_config_c3(X_mix, distances, seed, n_runs, K, config):
    all_H, all_loss = [], []
    for r in range(n_runs):
        if config["cls"] == "TwoStage":
            model = TwoStageNMF(
                n_components=K,
                stage1_beta=config["stage1_beta"],
                stage2_beta=config["stage2_beta"],
                max_iter=500, random_state=seed + r * 7,
                normalize_h=True, normalize_bands=True,
                fs_method="entropy", fs_scope="per_band",
                fs_fraction=config["fs_fraction"],
                bandwidth=config["bandwidth"],
            )
            model.fit(X_mix, distances)
            all_H.append(model.H_.copy())
            loss = model.errors_[-1][1] if model.errors_ else np.inf
            all_loss.append(loss)
        else:
            model = BetaMultibandNMF(
                n_components=K, beta=config["beta"],
                max_iter=500, random_state=seed + r * 7,
                normalize_h=True, normalize_bands=True,
                bandwidth=config["bandwidth"],
            )
            model.fit(X_mix, distances)
            all_H.append(model.H_.copy())
            loss = model.errors_[-1][1] if model.errors_ else np.inf
            all_loss.append(loss)

    return consensus_H_trimmed(all_H, all_loss), all_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--n-runs", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    logfile = os.path.join(args.outdir, "multi_ensemble_log.txt")
    all_results = []
    outfile = os.path.join(args.outdir, "multi_ensemble.csv")

    for seed in args.seeds:
        msg = f"\n{'='*60}\nSeed {seed}"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        config_H = {}
        for cname, cfg in CONFIGS.items():
            t0 = time.time()
            H_c, losses = run_config_c3(X_mix, distances, seed,
                                        args.n_runs, K, cfg)
            elapsed = time.time() - t0
            config_H[cname] = H_c

            r = evaluate(H_c, true_fracs, cname, elapsed, seed)
            all_results.append(r)
            msg = f"  {cname:25s}: MAE={r['MAE']:.5f} ({elapsed:.1f}s)"
            print(msg, flush=True)
            with open(logfile, "a") as f:
                f.write(msg + "\n")

        # Ensemble: average across configs (match to Config A)
        t0_ens = time.time()
        H_list = list(config_H.values())
        ref_H = H_list[0]
        matched = [H_list[0]]
        for H in H_list[1:]:
            perm, _ = hungarian_match_corr(H.T, ref_H.T)
            inv_perm = np.argsort(perm)
            matched.append(H[inv_perm].copy())

        H_ens = np.maximum(np.mean(np.stack(matched), axis=0), 0)
        elapsed_ens = time.time() - t0_ens + sum(
            r["elapsed_seconds"] for r in all_results[-len(CONFIGS):]
        )
        r = evaluate(H_ens, true_fracs, "Ensemble_all", elapsed_ens, seed)
        all_results.append(r)
        msg = f"  Ensemble_all        : MAE={r['MAE']:.5f}"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        # Ensemble top 2 (A + B, the best individual configs expected)
        H_top2 = [config_H["A_bw5_FrobKL"], config_H["B_bw10_FrobKL"]]
        perm, _ = hungarian_match_corr(H_top2[1].T, H_top2[0].T)
        inv_perm = np.argsort(perm)
        H_ens2 = np.maximum(np.mean(
            np.stack([H_top2[0], H_top2[1][inv_perm]]), axis=0), 0)
        r = evaluate(H_ens2, true_fracs, "Ensemble_AB", elapsed_ens, seed)
        all_results.append(r)
        msg = f"  Ensemble_AB         : MAE={r['MAE']:.5f}"
        print(msg, flush=True)
        with open(logfile, "a") as f:
            f.write(msg + "\n")

        pd.DataFrame(all_results).to_csv(outfile, index=False)
        gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print(f"\n{'='*60}", flush=True)
    print("=== Summary ===", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
