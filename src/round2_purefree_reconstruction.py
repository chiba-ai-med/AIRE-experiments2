#!/usr/bin/env python3
"""§2: Pure-sample-free contact map reconstruction.

Previous Round 1 used pure samples in both NMF fitting AND NNLS calibration.
This experiment removes pure samples entirely:
  - NMF fit on mixture-only data (reference-free)
  - NNLS W reconstruction using only mixture H columns
  - Baselines: Oracle (true H), mean map, random H

Usage:
  python src/round2_purefree_reconstruction.py \
    --sim-dir output/simulation_100000 \
    --outdir results/contact_reconstruction \
    --n-repeats 5 --seed 42
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import pearsonr

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, normalize_H_colsum1, generate_mixtures
)


def insulation_score(mat, window=5):
    n = mat.shape[0]
    s = np.full(n, np.nan)
    for i in range(window, n - window):
        s[i] = np.mean(mat[i - window:i, i:i + window])
    v = ~np.isnan(s)
    if v.sum() > 0 and np.std(s[v]) > 0:
        s[v] = (s[v] - np.mean(s[v])) / np.std(s[v])
    return s


def find_tad_boundaries(ins, min_prom=0.5):
    bounds = []
    for i in range(1, len(ins) - 1):
        if np.isnan(ins[i]):
            continue
        if ins[i] < ins[i - 1] and ins[i] < ins[i + 1]:
            lm = np.nanmax(ins[max(0, i - 5):i])
            rm = np.nanmax(ins[i + 1:min(len(ins), i + 6)])
            if min(lm - ins[i], rm - ins[i]) > min_prom:
                bounds.append(i)
    return np.array(bounds)


def boundary_metrics(true_b, pred_b, tol=2):
    if len(true_b) == 0 or len(pred_b) == 0:
        return np.nan, np.nan, np.nan
    tp = sum(any(abs(p - t) <= tol for t in true_b) for p in pred_b)
    prec = tp / len(pred_b) if len(pred_b) > 0 else 0
    rec = tp / len(true_b) if len(true_b) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    return prec, rec, f1


def nnls_reconstruct_W(X, H):
    N, M = X.shape
    K = H.shape[0]
    W = np.zeros((N, K))
    H_T = H.T
    for i in range(N):
        w_i, _ = nnls(H_T, X[i, :])
        W[i, :] = w_i
    return W


def evaluate_reconstruction(W_pred, X_pure, feat_df, chroms, K=4):
    metrics = {"insul_r": [], "tad_f1": [], "contact_r": []}

    for chrom in chroms:
        chr_mask = feat_df["chrom"] == chrom
        cf = feat_df[chr_mask]
        if len(cf) == 0:
            continue

        bins = sorted(set(cf["bin_i"]) | set(cf["bin_j"]))
        n_bins = len(bins)
        if n_bins < 20:
            continue
        b2i = {b: i for i, b in enumerate(bins)}
        global_idx = cf.index.values
        b1_idx = np.array([b2i[b] for b in cf["bin_i"]])
        b2_idx = np.array([b2i[b] for b in cf["bin_j"]])

        for ct in range(K):
            mat_true = np.zeros((n_bins, n_bins))
            mat_pred = np.zeros((n_bins, n_bins))

            for k, gidx in enumerate(global_idx):
                mat_true[b1_idx[k], b2_idx[k]] = X_pure[gidx, ct]
                mat_true[b2_idx[k], b1_idx[k]] = X_pure[gidx, ct]
                mat_pred[b1_idx[k], b2_idx[k]] = W_pred[gidx, ct]
                mat_pred[b2_idx[k], b1_idx[k]] = W_pred[gidx, ct]

            # Contact-level correlation
            vals_t = X_pure[global_idx, ct]
            vals_p = W_pred[global_idx, ct]
            if np.std(vals_t) > 0 and np.std(vals_p) > 0:
                r, _ = pearsonr(vals_t, vals_p)
                metrics["contact_r"].append(r)

            ins_true = insulation_score(mat_true)
            ins_pred = insulation_score(mat_pred)
            valid = ~(np.isnan(ins_true) | np.isnan(ins_pred))
            if valid.sum() > 10:
                r, _ = pearsonr(ins_true[valid], ins_pred[valid])
                metrics["insul_r"].append(r)

            tad_true = find_tad_boundaries(ins_true)
            tad_pred = find_tad_boundaries(ins_pred)
            _, _, f1 = boundary_metrics(tad_true, tad_pred)
            metrics["tad_f1"].append(f1)

    return {k: np.nanmedian(v) for k, v in metrics.items()}


def run_riphammer_reffree(X_mix, distances, K, seed=42, max_iter=500):
    import riphammer
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=max_iter, random_state=seed,
        mode='single', normalize_h=True, normalize_bands=True,
    )
    model.fit(X_mix, distances, verbose=False)
    return model.H_, model.get_W_full()


def run_stdnmf_reffree(X_mix, K, seed=42, max_iter=500):
    from sklearn.decomposition import NMF
    model = NMF(n_components=K, init="random", random_state=seed, max_iter=max_iter)
    W = model.fit_transform(np.maximum(X_mix, 0))
    H = model.components_
    return H, W


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    X_full = np.load(os.path.join(args.sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(args.sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])
    distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)

    K = 4
    X_pure = X_full[:, :K]
    chroms = [f"chr{i}" for i in range(1, 20)]

    true_frac_df = pd.read_csv(os.path.join(args.sim_dir, "true_fractions.tsv"),
                               sep="\t", index_col=0)
    true_fracs_orig = np.column_stack([
        true_frac_df.index.astype(float).values,
        true_frac_df.values
    ])

    print(f"=== §2: Pure-sample-free contact map reconstruction ===")
    print(f"  N={X_full.shape[0]}, K={K}, M={args.M}, alpha={args.alpha}")
    print(f"  n_repeats={args.n_repeats}")

    all_rows = []

    # --- Condition 1: Original with pure samples (Round 1 baseline) ---
    print("\n--- Condition 1: With pure samples (original) ---")
    H_riph_orig = np.loadtxt(os.path.join(
        args.sim_dir.replace("simulation_100000", "nmf_simulation_100000"),
        "H_nmf_k4.tsv"))
    H_riph_norm = normalize_H_colsum1(H_riph_orig)
    W_nnls_pure = nnls_reconstruct_W(X_full, H_riph_norm)
    perm, _ = hungarian_match_corr(H_riph_norm[:, :K].T, np.eye(K))
    inv_perm = np.argsort(perm)
    W_ordered = W_nnls_pure[:, inv_perm]
    met = evaluate_reconstruction(W_ordered, X_pure, feat_df, chroms, K)
    print(f"  RIPHAMMER+pure: insul_r={met['insul_r']:.4f}, "
          f"TAD F1={met['tad_f1']:.4f}, contact_r={met['contact_r']:.4f}")
    all_rows.append({"condition": "with_pure", "method": "RIPHAMMER",
                     "repeat": 0, **met})

    # --- Condition 2: Reference-free (mix only) ---
    print(f"\n--- Condition 2: Reference-free (M={args.M}, alpha={args.alpha}) ---")
    for rep in range(args.n_repeats):
        seed_r = args.seed + rep * 100

        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha,
                                              np.random.RandomState(seed_r))

        for method_name, run_fn in [
            ("RIPHAMMER", lambda X, s: run_riphammer_reffree(X, distances, K, seed=s)),
            ("StdNMF", lambda X, s: run_stdnmf_reffree(X, K, seed=s)),
        ]:
            t0 = time.time()
            H, W_native = run_fn(X_mix, seed_r)
            elapsed = time.time() - t0

            H_norm = normalize_H_colsum1(H)
            W_nnls = nnls_reconstruct_W(X_mix, H_norm)

            perm_mix, _ = hungarian_match_corr(H_norm.T, true_fracs)
            inv_perm_mix = np.argsort(perm_mix)
            W_ordered_mix = W_nnls[:, inv_perm_mix]

            met = evaluate_reconstruction(W_ordered_mix, X_pure, feat_df, chroms, K)
            print(f"  [{rep+1}/{args.n_repeats}] {method_name}: "
                  f"insul_r={met['insul_r']:.4f}, TAD F1={met['tad_f1']:.4f}, "
                  f"contact_r={met['contact_r']:.4f} ({elapsed:.1f}s)")
            all_rows.append({"condition": "reffree", "method": method_name,
                             "repeat": rep, **met, "elapsed_s": elapsed})

    # --- Baselines ---
    print("\n--- Baselines ---")

    # Oracle: use true H (true_fracs) for the mix-only case
    X_mix_last, true_fracs_last = generate_mixtures(
        X_pure, args.M, args.alpha, np.random.RandomState(args.seed))
    H_oracle = true_fracs_last.T  # (K, M)
    W_oracle = nnls_reconstruct_W(X_mix_last, H_oracle)
    met = evaluate_reconstruction(W_oracle, X_pure, feat_df, chroms, K)
    print(f"  Oracle: insul_r={met['insul_r']:.4f}, TAD F1={met['tad_f1']:.4f}")
    all_rows.append({"condition": "oracle", "method": "Oracle", "repeat": 0, **met})

    # Mean map: average across all mixture samples
    X_mean = np.mean(X_mix_last, axis=1, keepdims=True)
    W_mean_rep = np.tile(X_mean, (1, K))
    met = evaluate_reconstruction(W_mean_rep, X_pure, feat_df, chroms, K)
    print(f"  Mean map: insul_r={met['insul_r']:.4f}, TAD F1={met['tad_f1']:.4f}")
    all_rows.append({"condition": "mean_map", "method": "MeanMap", "repeat": 0, **met})

    # Random H
    H_random = np.random.RandomState(args.seed).dirichlet(np.ones(K), args.M).T
    W_random = nnls_reconstruct_W(X_mix_last, H_random)
    met = evaluate_reconstruction(W_random, X_pure, feat_df, chroms, K)
    print(f"  Random H: insul_r={met['insul_r']:.4f}, TAD F1={met['tad_f1']:.4f}")
    all_rows.append({"condition": "random_H", "method": "RandomH", "repeat": 0, **met})

    df = pd.DataFrame(all_rows)
    outpath = os.path.join(args.outdir, "purefree_reconstruction.csv")
    df.to_csv(outpath, index=False)
    print(f"\n[saved] {outpath}")
    print(f"\n{df.to_string(index=False)}")


if __name__ == "__main__":
    main()
