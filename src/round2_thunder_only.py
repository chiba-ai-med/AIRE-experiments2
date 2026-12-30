#!/usr/bin/env python3
"""§1 supplement: Run THUNDER comparison only (after skip-thunder completes).

Runs THUNDER on selected conditions and appends results to the main CSV
in results/reference_free_thunder/reffree_comparison.csv.

Usage:
  python -I src/round2_thunder_only.py \
    --sim-dir output/simulation_100000 \
    --outdir results/reference_free_thunder \
    --M-values 20 --alphas 1.0 --n-repeats 5 --thunder-nrun 1
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures
)

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
THUNDER_TMPDIR = "/tmp/claude-1002/s/451074973018/scratchpad/thunder_reffree_tmp"


def run_thunder(X_mix, feature_names, contact_types, K, thunder_nrun=1, tag=""):
    os.makedirs(THUNDER_TMPDIR, exist_ok=True)
    prefix = f"thunder_{tag}_" if tag else "thunder_"
    input_path = os.path.join(THUNDER_TMPDIR, f"{prefix}input.tsv")
    output_H = os.path.join(THUNDER_TMPDIR, f"{prefix}H.tsv")
    output_W = os.path.join(THUNDER_TMPDIR, f"{prefix}W.tsv")

    df = pd.DataFrame({"feature_name": feature_names, "contact_type": contact_types})
    for j in range(X_mix.shape[1]):
        df[f"mix_{j}"] = X_mix[:, j]
    df.to_csv(input_path, sep="\t", index=False)

    cmd = [RSCRIPT, THUNDER_SCRIPT, input_path, output_H, output_W, str(K), str(thunder_nrun)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)

    if result.returncode != 0:
        print(f"  THUNDER failed: {result.stderr[-300:]}", file=sys.stderr)
        return None, None

    H_raw = pd.read_csv(output_H, sep="\t", index_col=0).values.T
    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H_raw, None


def evaluate_method(H, true_frac, method_name, elapsed):
    H_norm = normalize_H_colsum1(H)
    H_mix = H_norm.T
    perm, mc = hungarian_match_corr(H_mix, true_frac)
    metrics = compute_full_metrics(H_mix, true_frac, perm)
    perm_mae = hungarian_match_mae(H_mix, true_frac)
    metrics["MAE_by_mae_perm"] = compute_full_metrics(H_mix, true_frac, perm_mae)["MAE"]
    metrics["elapsed_seconds"] = elapsed
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--M-values", default="20")
    parser.add_argument("--alphas", default="1.0")
    parser.add_argument("--thunder-nrun", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    X_full = np.load(os.path.join(args.sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(args.sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])

    thunder_meta = pd.read_csv(
        os.path.join(args.sim_dir, "thunder_input.tsv"),
        sep="\t", usecols=["feature_name", "contact_type"])
    feature_names = thunder_meta["feature_name"].values
    contact_types = thunder_meta["contact_type"].values

    K = 4
    pure_X = X_full[:, :K]

    M_values = [int(x) for x in args.M_values.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]

    print(f"=== THUNDER-only §1 Comparison ===")
    print(f"  M: {M_values}, alpha: {alphas}, repeats: {args.n_repeats}")
    print(f"  THUNDER nrun: {args.thunder_nrun}")

    all_rows = []
    csv_path = os.path.join(args.outdir, "reffree_comparison.csv")

    total = len(M_values) * len(alphas) * args.n_repeats
    done = 0

    for M in M_values:
        for alpha in alphas:
            for rep in range(args.n_repeats):
                done += 1
                seed_rep = args.seed + rep * 1000 + M + int(alpha * 100)
                rng_rep = np.random.RandomState(seed_rep)
                X_mix, true_frac = generate_mixtures(pure_X, M, alpha, rng_rep)

                tag = f"M{M}_a{alpha}_r{rep}"
                print(f"\n[{done}/{total}] M={M}, alpha={alpha}, rep={rep}")

                t0 = time.time()
                H_t, _ = run_thunder(X_mix, feature_names, contact_types, K,
                                     thunder_nrun=args.thunder_nrun, tag=tag)
                t_t = time.time() - t0

                if H_t is not None:
                    met_t = evaluate_method(H_t, true_frac, "THUNDER", t_t)
                    print(f"  THUNDER: MAE={met_t['MAE']:.4f} r={met_t['mean_pearson_r']:.4f} ({t_t:.1f}s)")
                    all_rows.append({
                        "condition": "C_reffree", "method": "THUNDER",
                        "M": M, "alpha": alpha, "repeat": rep,
                        "MAE": met_t["MAE"], "RMSE": met_t["RMSE"],
                        "mean_pearson_r": met_t["mean_pearson_r"],
                        "mean_spearman_rho": met_t["mean_spearman_rho"],
                        "MAE_by_mae_perm": met_t.get("MAE_by_mae_perm", np.nan),
                        "elapsed_seconds": t_t,
                    })
                else:
                    print(f"  THUNDER: FAILED")
                    all_rows.append({
                        "condition": "C_reffree", "method": "THUNDER",
                        "M": M, "alpha": alpha, "repeat": rep,
                        "MAE": np.nan, "RMSE": np.nan,
                        "mean_pearson_r": np.nan, "mean_spearman_rho": np.nan,
                        "MAE_by_mae_perm": np.nan, "elapsed_seconds": t_t,
                    })

                pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    print(f"\n[saved] {csv_path}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
