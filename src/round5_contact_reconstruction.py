#!/usr/bin/env python3
"""Round 5 Section 12: Contact map reconstruction comparison.

Recovers per-cell-type contact patterns from NMF decomposition:
  X ≈ W @ H  →  W[:,k] = cell-type k's contact pattern
Compare W[:,k] vs true pure-sample X_pure[:,k] using Pearson r and SCC.

Methods: ConsFS+KL_5run (RIPHAMMER best) vs THUNDER R nrun=5.

Usage:
  python -I src/round5_contact_reconstruction.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round5/contact_reconstruction
"""
import argparse
import gc
import os
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/round5_contact_recon_tmp"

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
    feature_names = features.apply(
        lambda r: f"{r['chr']}_{r['bin_i']}_{r['bin_j']}", axis=1
    ).values
    contact_types = np.array(["intra"] * len(features))
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in PURE_TYPES]
    return X_bulk, features, distances, feature_names, contact_types, pure_idx


def recover_W_nnls(X, H):
    """Recover W via NNLS: for each feature i, solve H.T @ w = x[i]."""
    N = X.shape[0]
    K = H.shape[0]
    W = np.zeros((N, K))
    for i in range(N):
        w, _ = nnls(H.T, X[i])
        W[i] = w
    return W


def stratum_adjusted_corr(vec1, vec2, distances_chr, max_dist=None):
    """Stratum-adjusted correlation: weight per-distance Pearson r by n_pairs."""
    unique_d = np.unique(distances_chr)
    if max_dist is not None:
        unique_d = unique_d[unique_d <= max_dist]
    weights, corrs = [], []
    for d in unique_d:
        mask = distances_chr == d
        if mask.sum() < 3:
            continue
        v1, v2 = vec1[mask], vec2[mask]
        if np.std(v1) < 1e-10 or np.std(v2) < 1e-10:
            continue
        r, _ = stats.pearsonr(v1, v2)
        weights.append(mask.sum())
        corrs.append(r)
    if not weights:
        return np.nan
    w = np.array(weights, dtype=float)
    c = np.array(corrs)
    return float(np.sum(w * c) / np.sum(w))


def run_consfs_kl(X_mix, distances, seed, n_runs=5):
    best_H, best_loss = None, np.inf
    for r in range(n_runs):
        model = TwoStageNMF(
            n_components=4, stage1_beta=2.0, stage2_beta=1.0,
            max_iter=500, random_state=seed + r * 7,
            normalize_h=True, normalize_bands=True,
            fs_method="entropy", fs_scope="per_band",
            fs_fraction=0.15, bandwidth=5,
        )
        model.fit(X_mix, distances)
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        if loss < best_loss:
            best_loss = loss
            best_H = model.H_.copy()
    return best_H


def run_thunder_r(X_mix, feature_names, contact_types, K, nrun, tag):
    os.makedirs(TMPDIR, exist_ok=True)
    prefix = f"thunder_{tag}_"
    input_path = os.path.join(TMPDIR, f"{prefix}input.tsv")
    output_H = os.path.join(TMPDIR, f"{prefix}H.tsv")
    output_W = os.path.join(TMPDIR, f"{prefix}W.tsv")

    df = pd.DataFrame(X_mix)
    df.columns = [f"sample_{i}" for i in range(X_mix.shape[1])]
    df.insert(0, "feature_name", feature_names)
    df.insert(1, "contact_type", contact_types)
    df.to_csv(input_path, sep="\t", index=False)

    cmd = [RSCRIPT, THUNDER_SCRIPT, input_path, output_H, output_W,
           str(K), str(nrun)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        print(f"    THUNDER R stderr: {result.stderr[:200]}", flush=True)
        return None
    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T
    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H


def evaluate_reconstruction(W_recon, X_pure, features_df, distances, perm):
    """Compare reconstructed W columns to true pure samples per chromosome."""
    K = W_recon.shape[1]
    chroms = sorted(features_df["chr"].unique())
    results = []

    for chrom in chroms:
        mask = (features_df["chr"] == chrom).values
        dist_chr = distances[mask]

        for k in range(K):
            ct_idx = perm[k]
            recon_vec = W_recon[mask, k]
            true_vec = X_pure[mask, ct_idx]

            # Pearson r (scale-invariant)
            if np.std(recon_vec) > 1e-12 and np.std(true_vec) > 1e-12:
                r_val, _ = stats.pearsonr(recon_vec, true_vec)
            else:
                r_val = np.nan

            # SCC
            scc = stratum_adjusted_corr(recon_vec, true_vec, dist_chr)

            # Relative Frobenius (after scaling recon to match true)
            if np.linalg.norm(recon_vec) > 1e-12:
                scale = np.dot(true_vec, recon_vec) / (np.dot(recon_vec, recon_vec) + 1e-20)
                scaled_recon = recon_vec * scale
                rel_frob = np.linalg.norm(scaled_recon - true_vec) / (np.linalg.norm(true_vec) + 1e-20)
            else:
                rel_frob = np.nan

            results.append({
                "chromosome": chrom,
                "cell_type": PURE_TYPES[ct_idx],
                "component": k,
                "pearson_r": r_val,
                "SCC": scc,
                "relative_frobenius": rel_frob,
                "n_features": int(mask.sum()),
            })

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5000, 6000, 7000, 8000, 9000])
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--skip-thunder", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    X_bulk, features, distances, feature_names, contact_types, pure_idx = \
        load_simulation(args.sim_dir)
    X_pure = X_bulk[:, pure_idx]
    K = len(pure_idx)
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []

    for seed in args.seeds:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # --- ConsFS+KL_5run ---
        print("\n[ConsFS+KL_5run]", flush=True)
        t0 = time.time()
        H_rip = run_consfs_kl(X_mix, distances, seed)
        elapsed = time.time() - t0
        print(f"  NMF: {elapsed:.1f}s", flush=True)

        H_norm = normalize_H_colsum1(H_rip)
        perm, _ = hungarian_match_corr(H_norm.T, true_fracs)
        m = compute_full_metrics(H_norm.T, true_fracs, perm)
        print(f"  Deconv MAE={m['MAE']:.5f}", flush=True)

        print("  NNLS W recovery...", flush=True)
        t0 = time.time()
        W_rip = recover_W_nnls(X_mix, H_rip)
        print(f"  NNLS: {time.time()-t0:.1f}s", flush=True)

        metrics_rip = evaluate_reconstruction(W_rip, X_pure, features, distances, perm)
        metrics_rip["method"] = "ConsFS_KL_5run"
        metrics_rip["seed"] = seed
        metrics_rip["deconv_MAE"] = m["MAE"]
        all_results.append(metrics_rip)

        mean_r = metrics_rip["pearson_r"].mean()
        mean_scc = metrics_rip["SCC"].mean()
        print(f"  Recon: mean r={mean_r:.4f}, mean SCC={mean_scc:.4f}", flush=True)

        # --- THUNDER R ---
        if not args.skip_thunder:
            print("\n[THUNDER R nrun=5]", flush=True)
            t0 = time.time()
            H_th = run_thunder_r(X_mix, feature_names, contact_types, K, 5,
                                 f"recon_s{seed}")
            elapsed = time.time() - t0
            if H_th is not None:
                print(f"  NMF: {elapsed:.1f}s", flush=True)
                H_th_norm = normalize_H_colsum1(H_th)
                perm_th, _ = hungarian_match_corr(H_th_norm.T, true_fracs)
                m_th = compute_full_metrics(H_th_norm.T, true_fracs, perm_th)
                print(f"  Deconv MAE={m_th['MAE']:.5f}", flush=True)

                print("  NNLS W recovery...", flush=True)
                W_th = recover_W_nnls(X_mix, H_th)

                metrics_th = evaluate_reconstruction(
                    W_th, X_pure, features, distances, perm_th)
                metrics_th["method"] = "THUNDER_R_nrun5"
                metrics_th["seed"] = seed
                metrics_th["deconv_MAE"] = m_th["MAE"]
                all_results.append(metrics_th)

                mean_r_th = metrics_th["pearson_r"].mean()
                mean_scc_th = metrics_th["SCC"].mean()
                print(f"  Recon: mean r={mean_r_th:.4f}, mean SCC={mean_scc_th:.4f}",
                      flush=True)
            else:
                print("  THUNDER R FAILED", flush=True)

        # Incremental save
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(os.path.join(args.outdir, "contact_reconstruction.csv"),
                        index=False)
        gc.collect()

    # Final summary
    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(os.path.join(args.outdir, "contact_reconstruction.csv"),
                    index=False)

    print(f"\n{'='*60}", flush=True)
    print("=== Summary by method × cell type ===", flush=True)
    summary = combined.groupby(["method", "cell_type"]).agg(
        mean_r=("pearson_r", "mean"),
        mean_SCC=("SCC", "mean"),
        mean_rel_frob=("relative_frobenius", "mean"),
    ).reset_index()
    print(summary.to_string(index=False), flush=True)

    print("\n=== Overall by method ===", flush=True)
    overall = combined.groupby("method").agg(
        mean_r=("pearson_r", "mean"),
        std_r=("pearson_r", "std"),
        mean_SCC=("SCC", "mean"),
        mean_rel_frob=("relative_frobenius", "mean"),
    ).reset_index()
    print(overall.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
