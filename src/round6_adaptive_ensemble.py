#!/usr/bin/env python3
"""Round 6 Section 5: Adaptive ensemble without ground truth.

Select or combine RIPHAMMER configs per-seed using only reconstruction error,
without access to the true H. Strategies:
  1. Residual-based selection: pick config with lowest reconstruction error
  2. Residual-weighted average: weight configs by inverse reconstruction error
  3. Agreement-based: pick config whose H is most similar to others (consensus)
  4. Stability-based: pick config with lowest variance across its own restarts

Usage:
  python -I src/round6_adaptive_ensemble.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/adaptive_ensemble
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

CONFIGS = {
    "R5_bw5": dict(
        stage1_beta=2.0, stage2_beta=1.0, bandwidth=5,
        fs_fraction=0.15, n_runs=20,
    ),
    "R4_bw1": dict(
        stage1_beta=2.0, stage2_beta=1.0, bandwidth=1,
        fs_fraction=0.30, n_runs=5,
    ),
    "bw10_FrobKL": dict(
        stage1_beta=2.0, stage2_beta=1.0, bandwidth=10,
        fs_fraction=0.15, n_runs=10,
    ),
    "bw5_KLKL": dict(
        stage1_beta=1.0, stage2_beta=1.0, bandwidth=5,
        fs_fraction=0.15, n_runs=10,
    ),
}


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



def run_config(cfg_name, cfg, X_mix, distances, K, seed):
    """Run a single config and return (H_consensus, all_H, all_loss, final_loss, elapsed)."""
    n_runs = cfg["n_runs"]
    all_H, all_loss = [], []
    t0 = time.time()
    for r in range(n_runs):
        model = TwoStageNMF(
            n_components=K,
            stage1_beta=cfg["stage1_beta"],
            stage2_beta=cfg["stage2_beta"],
            max_iter=500,
            random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=cfg["fs_fraction"],
            bandwidth=cfg["bandwidth"],
        )
        model.fit(X_mix, distances)
        all_H.append(model.H_.copy())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
    elapsed = time.time() - t0

    H_c3 = consensus_trimmed(all_H, all_loss)
    final_loss = min(all_loss)

    return H_c3, all_H, all_loss, final_loss, elapsed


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
                        default=[10000, 11000, 12000, 13000, 14000,
                                 15000, 16000, 17000, 18000, 19000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print("Loaded: %d features, K=%d" % (X_pure.shape[0], K), flush=True)

    outfile = os.path.join(args.outdir, "adaptive_ensemble.csv")
    all_results = []
    done_seeds = set()
    if os.path.exists(outfile):
        existing = pd.read_csv(outfile)
        all_results = existing.to_dict("records")
        done_seeds = set(existing["seed"].unique())
        print("Resuming: %d existing results" % len(all_results), flush=True)

    for seed in args.seeds:
        if seed in done_seeds:
            print("\nSeed %d: already done" % seed, flush=True)
            continue

        print("\n%s\nSeed %d" % ("=" * 60, seed), flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        t_total = time.time()
        config_results = {}
        for cfg_name, cfg in CONFIGS.items():
            print("  Config: %s" % cfg_name, flush=True)
            H_c3, all_H, all_loss, final_loss, elapsed = run_config(
                cfg_name, cfg, X_mix, distances, K, seed)

            r = evaluate(H_c3, true_fracs, cfg_name, elapsed, seed)
            all_results.append(r)
            print("    C3 MAE=%.5f (%.1fs)" % (r["MAE"], elapsed), flush=True)

            H_c3_norm = normalize_H_colsum1(H_c3)
            restart_var = np.mean(
                np.var(np.stack(match_H_to_ref(all_H, int(np.argmin(all_loss)))),
                       axis=0)
            )

            config_results[cfg_name] = {
                "H": H_c3, "H_norm": H_c3_norm,
                "nmf_loss": final_loss, "restart_var": restart_var,
                "elapsed": elapsed,
            }

        total_elapsed = time.time() - t_total

        # === Adaptive strategies ===

        # S1: NMF-loss selection (lowest final NMF loss)
        best_loss = min(config_results, key=lambda c: config_results[c]["nmf_loss"])
        r = evaluate(config_results[best_loss]["H"], true_fracs,
                     "adapt_loss_select", total_elapsed, seed)
        all_results.append(r)
        print("  adapt_loss_select -> %s, MAE=%.5f" % (best_loss, r["MAE"]),
              flush=True)

        # S2: Loss-weighted average
        losses = np.array([config_results[c]["nmf_loss"] for c in CONFIGS])
        inv_err = 1.0 / (losses + 1e-12)
        weights = inv_err / inv_err.sum()
        Hs = [config_results[c]["H_norm"] for c in CONFIGS]
        ref_H = Hs[0]
        aligned = [ref_H]
        for H_other in Hs[1:]:
            perm, _ = hungarian_match_corr(H_other.T, ref_H.T)
            inv_perm = np.argsort(perm)
            aligned.append(H_other[inv_perm])
        H_wavg = np.zeros_like(ref_H)
        for w_i, H_i in zip(weights, aligned):
            H_wavg += w_i * H_i
        H_wavg = np.maximum(H_wavg, 0)
        r = evaluate(H_wavg, true_fracs, "adapt_loss_wavg", total_elapsed, seed)
        all_results.append(r)
        print("  adapt_recon_wavg MAE=%.5f" % r["MAE"], flush=True)

        # S3: Agreement-based (most similar to others)
        n_cfg = len(CONFIGS)
        agree_scores = np.zeros(n_cfg)
        cfg_names = list(CONFIGS.keys())
        for i in range(n_cfg):
            for j in range(n_cfg):
                if i != j:
                    Hi = aligned[i] if i == 0 else aligned[i]
                    Hj = aligned[j] if j == 0 else aligned[j]
                    agree_scores[i] += np.corrcoef(Hi.ravel(), Hj.ravel())[0, 1]
        best_agree = cfg_names[int(np.argmax(agree_scores))]
        r = evaluate(config_results[best_agree]["H"], true_fracs,
                     "adapt_agreement", total_elapsed, seed)
        all_results.append(r)
        print("  adapt_agreement -> %s, MAE=%.5f" % (best_agree, r["MAE"]),
              flush=True)

        # S4: Stability-based (lowest restart variance)
        best_stable = min(config_results,
                          key=lambda c: config_results[c]["restart_var"])
        r = evaluate(config_results[best_stable]["H"], true_fracs,
                     "adapt_stability", total_elapsed, seed)
        all_results.append(r)
        print("  adapt_stability -> %s, MAE=%.5f" % (best_stable, r["MAE"]),
              flush=True)

        # S5: Simple average of all configs
        H_avg = np.mean(np.stack(aligned), axis=0)
        H_avg = np.maximum(H_avg, 0)
        r = evaluate(H_avg, true_fracs, "adapt_simple_avg", total_elapsed, seed)
        all_results.append(r)
        print("  adapt_simple_avg MAE=%.5f" % r["MAE"], flush=True)

        del config_results
        gc.collect()
        pd.DataFrame(all_results).to_csv(outfile, index=False)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)

    print("\n%s\n=== Summary ===" % ("=" * 60), flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        n=("MAE", "count"),
    ).sort_values("MAE_mean")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
