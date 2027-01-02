#!/usr/bin/env python3
"""Round 6 Section 6: Calibration diagnostic.

Diagnoses why MAE remains at ~0.033 despite Pearson r=0.993.
Per-cell-type and per-sample MAE decomposition, bias analysis.

Usage:
  cd /home/koki/dev/AIRE-experiments2
  python -I src/round6_calibration_diagnostic.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round6/calibration
"""
import argparse
import os
import sys
import time
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from experimental.hybrid_nmf import TwoStageNMF
from experiment_utils import (
    generate_mixtures,
    hungarian_match_corr,
    normalize_H_colsum1,
    compute_full_metrics,
)

PURE_TYPES = ["CD4_SP_thymocyte", "DN_thymocyte", "DP_thymocyte", "Mature_Treg_GFP"]
CT_SHORT = ["CD4_SP", "DN", "DP", "Treg_GFP"]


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


def run_riphammer(X_mix, distances, K, seed, n_runs=20, bandwidth=5,
                  fs_fraction=0.15, stage1_beta=2, stage2_beta=1):
    all_H, all_loss = [], []
    for r in range(n_runs):
        model = TwoStageNMF(
            n_components=K, stage1_beta=stage1_beta, stage2_beta=stage2_beta,
            max_iter=500, random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=fs_fraction, bandwidth=bandwidth,
        )
        model.fit(X_mix, distances)
        all_H.append(model.H_.copy())
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
    return consensus_trimmed(all_H, all_loss), all_H, all_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print("Loaded: %d features, K=%d" % (X_pure.shape[0], K), flush=True)

    all_rows = []

    for seed in args.seeds:
        print("\n" + "=" * 60, flush=True)
        print("Seed %d" % seed, flush=True)
        t0 = time.time()

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)
        print("  Mixtures: X=%s, true_H=%s" % (str(X_mix.shape), str(true_fracs.shape)),
              flush=True)

        H_c3, all_H, all_loss = run_riphammer(X_mix, distances, K, seed)
        elapsed = time.time() - t0

        H_norm = normalize_H_colsum1(H_c3)
        perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
        pred_H = H_norm[perm].T
        true_H = true_fracs

        overall_mae = np.mean(np.abs(true_H - pred_H))
        overall_r = np.corrcoef(true_H.ravel(), pred_H.ravel())[0, 1]
        print("  Overall: MAE=%.4f, r=%.4f (%.1fs)" % (overall_mae, overall_r, elapsed),
              flush=True)

        print("  Per-cell-type:", flush=True)
        for j in range(K):
            ct = CT_SHORT[j]
            errors = true_H[:, j] - pred_H[:, j]
            mae = np.mean(np.abs(errors))
            bias = np.mean(errors)
            rmse = np.sqrt(np.mean(errors ** 2))
            true_mean = np.mean(true_H[:, j])
            pred_mean = np.mean(pred_H[:, j])
            r_ct = np.corrcoef(true_H[:, j], pred_H[:, j])[0, 1]
            print("    %12s: MAE=%.4f bias=%+.4f r=%.4f true_mean=%.3f pred_mean=%.3f"
                  % (ct, mae, bias, r_ct, true_mean, pred_mean), flush=True)

            all_rows.append({
                "seed": seed, "cell_type": ct,
                "mae": mae, "bias": bias, "rmse": rmse,
                "pearson_r": r_ct, "true_mean": true_mean, "pred_mean": pred_mean,
                "overall_mae": overall_mae, "overall_r": overall_r,
                "elapsed": elapsed,
            })

        per_sample_mae = np.mean(np.abs(true_H - pred_H), axis=1)
        worst = np.argmax(per_sample_mae)
        print("  Per-sample MAE: worst=sample[%d] (MAE=%.4f)" % (worst, per_sample_mae[worst]),
              flush=True)
        print("    true: %s" % np.array2string(true_H[worst], precision=3), flush=True)
        print("    pred: %s" % np.array2string(pred_H[worst], precision=3), flush=True)

        # Fraction-dependent error analysis
        print("  Fraction-error correlation:", flush=True)
        for j in range(K):
            ct = CT_SHORT[j]
            abs_err = np.abs(true_H[:, j] - pred_H[:, j])
            corr = np.corrcoef(true_H[:, j], abs_err)[0, 1]
            print("    %12s: r(true_frac, |error|) = %.3f" % (ct, corr), flush=True)

    df = pd.DataFrame(all_rows)
    outfile = os.path.join(args.outdir, "calibration_diagnostic.csv")
    df.to_csv(outfile, index=False)
    print("\n" + "=" * 60, flush=True)
    print("SUMMARY", flush=True)
    summary = df.groupby("cell_type").agg(
        mae=("mae", "mean"), mae_std=("mae", "std"),
        bias=("bias", "mean"), bias_std=("bias", "std"),
        r=("pearson_r", "mean"),
    ).sort_values("mae", ascending=False)
    print(summary.to_string(), flush=True)
    print("\nSaved: %s" % outfile, flush=True)


if __name__ == "__main__":
    main()
