#!/usr/bin/env python3
"""Common NNLS contact map reconstruction for all methods.

For each method's H, solve:
  min ||X[i, :] - w_i @ H||^2  s.t. w_i >= 0
for each feature i, using the same full-genome X.

This provides a fair comparison of contact map recovery quality
when all methods use the same reconstruction procedure.

Usage:
  python src/nnls_contact_reconstruction.py --sim-dir output/simulation_100000 \
    --nmf-dir output/nmf_simulation_100000 \
    --outdir output/additional_experiments/thunder_unified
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
from experiment_utils import normalize_H_colsum1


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
    """Reconstruct W via NNLS: for each feature i, solve min ||x_i - H^T w_i||."""
    N, M = X.shape
    K = H.shape[0]
    W = np.zeros((N, K))
    H_T = H.T  # (M, K)

    for i in range(N):
        w_i, _ = nnls(H_T, X[i, :])
        W[i, :] = w_i
        if (i + 1) % 200000 == 0:
            print(f"    NNLS: {i+1}/{N}", flush=True)

    return W


def evaluate_tad_one_method(W, feat_df, X_pure, chroms, method_name, K=4,
                            pure_indices=None):
    """Evaluate TAD metrics for a single W matrix."""
    if pure_indices is None:
        pure_indices = list(range(K))

    results = {f"{method_name}_f1": [], f"{method_name}_insul_r": []}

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
                mat_pred[b1_idx[k], b2_idx[k]] = W[gidx, ct]
                mat_pred[b2_idx[k], b1_idx[k]] = W[gidx, ct]

            ins_true = insulation_score(mat_true)
            ins_pred = insulation_score(mat_pred)
            valid = ~(np.isnan(ins_true) | np.isnan(ins_pred))

            if valid.sum() > 10:
                r, _ = pearsonr(ins_true[valid], ins_pred[valid])
            else:
                r = np.nan
            results[f"{method_name}_insul_r"].append(r)

            tad_true = find_tad_boundaries(ins_true)
            tad_pred = find_tad_boundaries(ins_pred)
            _, _, f1 = boundary_metrics(tad_true, tad_pred)
            results[f"{method_name}_f1"].append(f1)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--nmf-dir", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    X = np.load(os.path.join(args.sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(args.sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])
    K = 4
    X_pure = X[:, :K]

    # Load H matrices
    H_riph = np.loadtxt(os.path.join(args.nmf_dir, "H_nmf_k4.tsv"))
    W_riph = np.loadtxt(os.path.join(args.nmf_dir, "W_nmf_k4.tsv"))

    from sklearn.decomposition import NMF
    model = NMF(n_components=K, init="random", random_state=42, max_iter=500)
    W_std_native = model.fit_transform(np.maximum(X, 0))
    H_std = model.components_

    H_thunder_df = pd.read_csv(
        os.path.join(args.sim_dir, "thunder_H_fullgenome_v2.tsv"),
        sep="\t", index_col=0)
    H_thunder = H_thunder_df.values.T  # (K, M)

    chroms = [f"chr{i}" for i in range(1, 20)]

    # Map components to cell types using pure samples
    def map_comps(H):
        H_pure = H[:, :K]
        col_order = []
        for ct in range(K):
            col_order.append(np.argmax(H_pure[:, ct]))
        return col_order

    methods = {
        "RIPHAMMER": (H_riph, W_riph),
        "StdNMF": (H_std, W_std_native),
    }

    all_results = {}

    # Evaluation A: Native W
    print("=== Evaluation A: Native W ===")
    for name, (H, W_native) in methods.items():
        order = map_comps(H)
        W_ordered = W_native[:, order]
        res = evaluate_tad_one_method(W_ordered, feat_df, X_pure, chroms, name, K)
        for k, v in res.items():
            all_results[f"A_{k}"] = v
        f1_med = np.nanmedian(res[f"{name}_f1"])
        insul_med = np.nanmedian(res[f"{name}_insul_r"])
        print(f"  {name}: F1={f1_med:.4f}, insul_r={insul_med:.4f}")

    # Evaluation C: Common NNLS reconstruction
    print("\n=== Evaluation C: Common NNLS Reconstruction ===")
    for name, (H, _) in list(methods.items()) + [("THUNDER", (H_thunder, None))]:
        print(f"\n  Reconstructing W for {name}...")
        t0 = time.time()
        W_nnls = nnls_reconstruct_W(X, H)
        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s")

        order = map_comps(H)
        W_ordered = W_nnls[:, order]
        res = evaluate_tad_one_method(W_ordered, feat_df, X_pure, chroms,
                                      f"{name}_NNLS", K)
        for k, v in res.items():
            all_results[f"C_{k}"] = v
        f1_med = np.nanmedian(res[f"{name}_NNLS_f1"])
        insul_med = np.nanmedian(res[f"{name}_NNLS_insul_r"])
        print(f"  {name}+NNLS: F1={f1_med:.4f}, insul_r={insul_med:.4f}")

    # Save
    with open(os.path.join(args.outdir, "nnls_reconstruction.json"), "w") as f:
        json.dump({k: [float(x) if not np.isnan(x) else None for x in v]
                   for k, v in all_results.items()}, f, indent=2)

    # Summary
    print("\n=== Summary ===")
    for key in sorted(all_results.keys()):
        vals = [x for x in all_results[key] if not np.isnan(x)]
        if vals:
            print(f"  {key}: median={np.median(vals):.4f}, "
                  f"mean={np.mean(vals):.4f}, n={len(vals)}")

    print(f"\n[saved] {args.outdir}/nnls_reconstruction.json")


if __name__ == "__main__":
    main()
