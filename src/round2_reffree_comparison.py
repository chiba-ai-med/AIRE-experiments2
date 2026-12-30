#!/usr/bin/env python3
"""Round 2 §1: Complete reference-free comparison — RIPHAMMER vs THUNDER vs StdNMF.

Usage:
  python -I src/round2_reffree_comparison.py --sim-dir output/simulation_100000 \
    --outdir results/reference_free --n-repeats 10

  # Quick test (2 conditions only):
  python -I src/round2_reffree_comparison.py --sim-dir output/simulation_100000 \
    --outdir results/reference_free --main-only --n-repeats 2

  # Skip THUNDER (fast, RIPHAMMER+StdNMF only):
  python -I src/round2_reffree_comparison.py --sim-dir output/simulation_100000 \
    --outdir results/reference_free --skip-thunder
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
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures
)

THUNDER_TMPDIR = "/tmp/claude-1002/s/451074973018/scratchpad/thunder_tmp"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"


def run_riphammer(X, distances, K, seed=42, max_iter=500):
    import riphammer
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=max_iter, random_state=seed,
        mode="single", normalize_h=True, normalize_bands=True,
    )
    model.fit(X, distances, verbose=False)
    return model.H_, model.get_W_full(), model.reconstruction_error_


def run_stdnmf(X, K, seed=42, max_iter=500):
    from sklearn.decomposition import NMF
    model = NMF(n_components=K, init="random", random_state=seed, max_iter=max_iter)
    W = model.fit_transform(np.maximum(X, 0))
    H = model.components_
    return H, W, model.reconstruction_err_


def run_thunder(X_mix, feature_names, contact_types, K, thunder_nrun=1, tag=""):
    os.makedirs(THUNDER_TMPDIR, exist_ok=True)
    prefix = f"thunder_{tag}_" if tag else "thunder_"
    input_path = os.path.join(THUNDER_TMPDIR, f"{prefix}input.tsv")
    output_H = os.path.join(THUNDER_TMPDIR, f"{prefix}H.tsv")
    output_W = os.path.join(THUNDER_TMPDIR, f"{prefix}W.tsv")

    df = pd.DataFrame(X_mix)
    df.columns = [f"sample_{i}" for i in range(X_mix.shape[1])]
    df.insert(0, "feature_name", feature_names)
    df.insert(1, "contact_type", contact_types)
    df.to_csv(input_path, sep="\t", index=False)

    cmd = [RSCRIPT, THUNDER_SCRIPT, input_path, output_H, output_W, str(K), str(thunder_nrun)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)

    if result.returncode != 0:
        print(f"  THUNDER failed: {result.stderr[-500:]}", file=sys.stderr)
        return None, None

    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T  # (K, M)
    W_df = pd.read_csv(output_W, sep="\t")
    W = W_df.iloc[:, 1:].values

    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)

    return H, W


def evaluate_method(H, true_frac, method_name, elapsed):
    K = H.shape[0]
    H_norm = normalize_H_colsum1(H)
    H_mix = H_norm.T  # (M, K)

    perm, mc = hungarian_match_corr(H_mix, true_frac)
    metrics = compute_full_metrics(H_mix, true_frac, perm)

    perm_mae = hungarian_match_mae(H_mix, true_frac)
    metrics_mae = compute_full_metrics(H_mix, true_frac, perm_mae)
    metrics["MAE_by_mae_perm"] = metrics_mae["MAE"]
    metrics["elapsed_seconds"] = elapsed
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--M-values", default="6,10,20,40,80")
    parser.add_argument("--alphas", default="0.5,1.0,5.0")
    parser.add_argument("--thunder-nrun", type=int, default=1,
                        help="NMF nrun inside THUNDER R (1=fast, 10=full)")
    parser.add_argument("--skip-thunder", action="store_true")
    parser.add_argument("--main-only", action="store_true",
                        help="Only M=20 alpha=0.5,1.0")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    X_full = np.load(os.path.join(args.sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(args.sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])
    distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)

    thunder_meta = pd.read_csv(
        os.path.join(args.sim_dir, "thunder_input.tsv"),
        sep="\t", usecols=["feature_name", "contact_type"])
    feature_names = thunder_meta["feature_name"].values
    contact_types = thunder_meta["contact_type"].values

    N = X_full.shape[0]
    K = 4
    pure_X = X_full[:, :K]

    M_values = [int(x) for x in args.M_values.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]

    if args.main_only:
        M_values = [20]
        alphas = [0.5, 1.0]

    methods_to_run = ["RIPHAMMER", "StdNMF"]
    if not args.skip_thunder:
        methods_to_run.append("THUNDER")

    print(f"=== Round 2 §1: Reference-free Comparison ===")
    print(f"  N={N}, K={K}")
    print(f"  M: {M_values}, alpha: {alphas}, repeats: {args.n_repeats}")
    print(f"  Methods: {methods_to_run}")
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

                print(f"\n[{done}/{total}] M={M}, alpha={alpha}, rep={rep}")

                # RIPHAMMER
                t0 = time.time()
                H_r, W_r, _ = run_riphammer(X_mix, distances, K,
                                             seed=seed_rep, max_iter=args.max_iter)
                t_r = time.time() - t0
                met_r = evaluate_method(H_r, true_frac, "RIPHAMMER", t_r)
                print(f"  RIPHAMMER: MAE={met_r['MAE']:.4f} r={met_r['mean_pearson_r']:.4f} ({t_r:.1f}s)")

                # StdNMF
                t0 = time.time()
                H_s, W_s, _ = run_stdnmf(X_mix, K, seed=seed_rep,
                                          max_iter=args.max_iter)
                t_s = time.time() - t0
                met_s = evaluate_method(H_s, true_frac, "StdNMF", t_s)
                print(f"  StdNMF:    MAE={met_s['MAE']:.4f} r={met_s['mean_pearson_r']:.4f} ({t_s:.1f}s)")

                for method, met in [("RIPHAMMER", met_r), ("StdNMF", met_s)]:
                    all_rows.append({
                        "condition": "C_reffree",
                        "method": method,
                        "M": M, "alpha": alpha, "repeat": rep,
                        "MAE": met["MAE"], "RMSE": met["RMSE"],
                        "mean_pearson_r": met["mean_pearson_r"],
                        "mean_spearman_rho": met["mean_spearman_rho"],
                        "MAE_by_mae_perm": met["MAE_by_mae_perm"],
                        "elapsed_seconds": met["elapsed_seconds"],
                    })

                # THUNDER
                if "THUNDER" in methods_to_run:
                    tag = f"M{M}_a{alpha}_r{rep}"
                    t0 = time.time()
                    H_t, W_t = run_thunder(
                        X_mix, feature_names, contact_types, K,
                        thunder_nrun=args.thunder_nrun, tag=tag)
                    t_t = time.time() - t0

                    if H_t is not None:
                        met_t = evaluate_method(H_t, true_frac, "THUNDER", t_t)
                        print(f"  THUNDER:   MAE={met_t['MAE']:.4f} r={met_t['mean_pearson_r']:.4f} ({t_t:.1f}s)")
                        all_rows.append({
                            "condition": "C_reffree",
                            "method": "THUNDER",
                            "M": M, "alpha": alpha, "repeat": rep,
                            "MAE": met_t["MAE"], "RMSE": met_t["RMSE"],
                            "mean_pearson_r": met_t["mean_pearson_r"],
                            "mean_spearman_rho": met_t["mean_spearman_rho"],
                            "MAE_by_mae_perm": met_t.get("MAE_by_mae_perm", np.nan),
                            "elapsed_seconds": met_t["elapsed_seconds"],
                        })
                    else:
                        print(f"  THUNDER:   FAILED")
                        all_rows.append({
                            "condition": "C_reffree", "method": "THUNDER",
                            "M": M, "alpha": alpha, "repeat": rep,
                            "MAE": np.nan, "RMSE": np.nan,
                            "mean_pearson_r": np.nan, "mean_spearman_rho": np.nan,
                            "MAE_by_mae_perm": np.nan, "elapsed_seconds": t_t,
                        })

                # Incremental save
                pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    print(f"\n[saved] {csv_path}  ({len(df)} rows)")

    # Summary table
    summary = df.groupby(["method", "M", "alpha"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"), r_std=("mean_pearson_r", "std"),
        time_mean=("elapsed_seconds", "mean"),
    ).round(4)
    summary_path = os.path.join(args.outdir, "reffree_summary.csv")
    summary.to_csv(summary_path)
    print(f"[saved] {summary_path}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
