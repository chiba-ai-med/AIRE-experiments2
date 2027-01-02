#!/usr/bin/env python3
"""Round 6: Optimized Ensemble on test seeds.

Drops Config C (KL single-stage, slowest, worst performing).
Adds R4/R5 integration (E1 average, E3 pooled trimmed).
Tests various ensemble combinations.

Usage:
  python -I src/round6_ensemble_optimized.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/ensemble_optimized \
    --seeds 10000 11000 12000 13000 14000 15000 16000 17000 18000 19000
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


def match_H_pair(H_target, H_ref):
    perm, _ = hungarian_match_corr(H_target.T, H_ref.T)
    inv_perm = np.argsort(perm)
    return H_target[inv_perm].copy()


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


MODEL_CONFIGS = {
    "R5_bw5": dict(
        cls="TwoStage", stage1_beta=2.0, stage2_beta=1.0,
        bandwidth=5, fs_fraction=0.15, n_runs=10,
    ),
    "R4_bw1": dict(
        cls="TwoStage", stage1_beta=2.0, stage2_beta=1.0,
        bandwidth=1, fs_fraction=0.30, n_runs=5,
    ),
    "bw10_FrobKL": dict(
        cls="TwoStage", stage1_beta=2.0, stage2_beta=1.0,
        bandwidth=10, fs_fraction=0.15, n_runs=10,
    ),
    "bw5_KLKL": dict(
        cls="TwoStage", stage1_beta=1.0, stage2_beta=1.0,
        bandwidth=5, fs_fraction=0.15, n_runs=10,
    ),
}


def run_model(X_mix, distances, seed, K, config):
    n_runs = config["n_runs"]
    all_H, all_loss = [], []
    for r in range(n_runs):
        model = TwoStageNMF(
            n_components=K,
            stage1_beta=config["stage1_beta"],
            stage2_beta=config["stage2_beta"],
            max_iter=500,
            random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=config["fs_fraction"],
            bandwidth=config["bandwidth"],
        )
        model.fit(X_mix, distances)
        all_H.append(model.H_.copy())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
    return all_H, all_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(10000, 20000, 1000)))
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "ensemble_optimized.csv")

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        model_Hs = {}
        model_all_H = {}
        model_all_loss = {}

        for mname, cfg in MODEL_CONFIGS.items():
            t0 = time.time()
            all_H, all_loss = run_model(X_mix, distances, seed, K, cfg)
            elapsed = time.time() - t0
            H_c3 = consensus_trimmed(all_H, all_loss)
            model_Hs[mname] = H_c3
            model_all_H[mname] = all_H
            model_all_loss[mname] = all_loss

            r = evaluate(H_c3, true_fracs, mname, elapsed, seed)
            all_results.append(r)
            print(f"  {mname:20s}: MAE={r['MAE']:.5f} ({elapsed:.1f}s)", flush=True)

        # Pooled consensus across R5+R4
        t0 = time.time()
        pooled_H = model_all_H["R5_bw5"] + model_all_H["R4_bw1"]
        pooled_loss = model_all_loss["R5_bw5"] + model_all_loss["R4_bw1"]
        H_pooled_c3 = consensus_trimmed(pooled_H, pooled_loss)
        H_pooled_med = consensus_median(pooled_H, pooled_loss)
        elapsed = time.time() - t0

        for name, H in [("pool_R4R5_c3", H_pooled_c3),
                         ("pool_R4R5_med", H_pooled_med)]:
            r = evaluate(H, true_fracs, name, elapsed, seed)
            all_results.append(r)
            print(f"  {name:20s}: MAE={r['MAE']:.5f}", flush=True)

        # Ensemble: average consensus H across models
        ref_H = model_Hs["R5_bw5"]
        for combo_name, combo_models in [
            ("ens_R4R5", ["R5_bw5", "R4_bw1"]),
            ("ens_ABD", ["R5_bw5", "bw10_FrobKL", "bw5_KLKL"]),
            ("ens_all4", list(MODEL_CONFIGS.keys())),
        ]:
            matched_list = [ref_H]
            for mn in combo_models:
                if mn == "R5_bw5":
                    continue
                matched_list.append(match_H_pair(model_Hs[mn], ref_H))
            H_ens = np.maximum(np.mean(np.stack(matched_list), axis=0), 0)
            r = evaluate(H_ens, true_fracs, combo_name, 0, seed)
            all_results.append(r)
            print(f"  {combo_name:20s}: MAE={r['MAE']:.5f}", flush=True)

        # Super ensemble: pool ALL restarts from all models
        t0 = time.time()
        super_H = []
        super_loss = []
        for mname in MODEL_CONFIGS:
            super_H.extend(model_all_H[mname])
            super_loss.extend(model_all_loss[mname])
        H_super_c3 = consensus_trimmed(super_H, super_loss)
        H_super_med = consensus_median(super_H, super_loss)
        elapsed = time.time() - t0

        for name, H in [("super_ens_c3", H_super_c3),
                         ("super_ens_med", H_super_med)]:
            r = evaluate(H, true_fracs, name, elapsed, seed)
            all_results.append(r)
            print(f"  {name:20s}: MAE={r['MAE']:.5f}", flush=True)

        pd.DataFrame(all_results).to_csv(outfile, index=False)
        gc.collect()

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}\n=== Summary ===", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
