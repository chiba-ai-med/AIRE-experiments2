#!/usr/bin/env python3
"""Split-half validation using existing pseudobulk mcool files.

Since raw pairs re-reading is I/O intensive (~15GB), this script uses
existing pseudobulk mcool files and randomly splits contacts at the
bin-pair level.

For each cell type:
  1. Load contact matrix from mcool at specified resolution
  2. Split non-zero contacts randomly into Group A and Group B
  3. Use Group A for mixture generation and NMF
  4. Evaluate recovered W against Group B ground truth

Usage:
  python src/split_half_mcool.py --dataset gage_seq \
    --pseudobulk-dir data/scHiC/gage_seq/pseudobulk \
    --outdir output/additional_experiments/phase5_splitcell/gage_seq \
    --n-splits 5 --n-mix 20 --seed 42
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import cooler
from scipy import stats
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics,
    normalize_H_colsum1, generate_mixtures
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


def load_vectorized_contacts(mcool_path, resolution, chroms, max_distance=50):
    """Load contacts from mcool and vectorize into feature matrix format."""
    clr = cooler.Cooler(f"{mcool_path}::resolutions/{resolution}")
    features = []
    values = []

    for chrom in chroms:
        try:
            mat = clr.matrix(balance=False).fetch(chrom)
        except Exception:
            continue
        n = mat.shape[0]
        for i in range(n):
            for j in range(i, min(n, i + max_distance + 1)):
                if mat[i, j] > 0:
                    features.append((chrom, i, j))
                    values.append(mat[i, j])

    feat_df = pd.DataFrame(features, columns=["chrom", "bin_i", "bin_j"])
    return feat_df, np.array(values, dtype=float)


def split_contacts_poisson(values, rng):
    """Split contacts into two groups using binomial splitting.

    For each bin-pair with count c, assign to Group A with probability 0.5.
    This preserves the statistical properties better than random feature splitting.
    """
    group_a = rng.binomial(values.astype(int), 0.5)
    group_b = values.astype(int) - group_a
    return group_a.astype(float), group_b.astype(float)


def evaluate_maps(W_pred, features, group_b_maps, K, perm, chroms):
    """Evaluate predicted W against Group B ground truth maps."""
    results = []
    inv_perm = np.argsort(perm)

    for chrom in chroms:
        chr_mask = features["chrom"] == chrom
        cf = features[chr_mask]
        if len(cf) == 0:
            continue

        bins = sorted(set(cf["bin_i"]) | set(cf["bin_j"]))
        n_bins = len(bins)
        if n_bins < 20:
            continue
        b2i = {b: i for i, b in enumerate(bins)}

        for ct in range(K):
            comp_idx = inv_perm[ct]

            mat_true = np.zeros((n_bins, n_bins))
            mat_pred = np.zeros((n_bins, n_bins))

            for idx, (_, row) in enumerate(cf.iterrows()):
                bi = b2i[row["bin_i"]]
                bj = b2i[row["bin_j"]]
                g_idx = np.where(chr_mask)[0][idx]

                mat_true[bi, bj] = group_b_maps[ct][g_idx]
                mat_true[bj, bi] = group_b_maps[ct][g_idx]

                mat_pred[bi, bj] = W_pred[g_idx, comp_idx]
                mat_pred[bj, bi] = W_pred[g_idx, comp_idx]

            true_flat = mat_true[np.triu_indices(n_bins, k=1)]
            pred_flat = mat_pred[np.triu_indices(n_bins, k=1)]

            if np.std(true_flat) > 1e-12 and np.std(pred_flat) > 1e-12:
                r_contact, _ = stats.pearsonr(true_flat, pred_flat)
            else:
                r_contact = np.nan

            ins_true = insulation_score(mat_true)
            ins_pred = insulation_score(mat_pred)
            valid = ~(np.isnan(ins_true) | np.isnan(ins_pred))
            if valid.sum() > 10:
                r_insul, _ = stats.pearsonr(ins_true[valid], ins_pred[valid])
            else:
                r_insul = np.nan

            tad_true = find_tad_boundaries(ins_true)
            tad_pred = find_tad_boundaries(ins_pred)
            prec, rec, f1 = boundary_metrics(tad_true, tad_pred)

            # Mean map baseline
            mean_map = np.mean([group_b_maps[k] for k in range(K)], axis=0)
            mat_mean = np.zeros((n_bins, n_bins))
            for idx, (_, row) in enumerate(cf.iterrows()):
                bi = b2i[row["bin_i"]]
                bj = b2i[row["bin_j"]]
                g_idx = np.where(chr_mask)[0][idx]
                mat_mean[bi, bj] = mean_map[g_idx]
                mat_mean[bj, bi] = mean_map[g_idx]
            mean_flat = mat_mean[np.triu_indices(n_bins, k=1)]
            if np.std(true_flat) > 1e-12 and np.std(mean_flat) > 1e-12:
                r_mean, _ = stats.pearsonr(true_flat, mean_flat)
            else:
                r_mean = np.nan

            results.append({
                "chrom": chrom, "celltype": ct,
                "contact_r": float(r_contact) if not np.isnan(r_contact) else None,
                "insulation_r": float(r_insul) if not np.isnan(r_insul) else None,
                "tad_prec": float(prec) if not np.isnan(prec) else None,
                "tad_rec": float(rec) if not np.isnan(rec) else None,
                "tad_f1": float(f1) if not np.isnan(f1) else None,
                "mean_map_r": float(r_mean) if not np.isnan(r_mean) else None,
                "n_bins": n_bins,
            })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pseudobulk-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-mix", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=100000)
    parser.add_argument("--max-distance", type=int, default=50)
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    mcool_files = sorted([f for f in os.listdir(args.pseudobulk_dir)
                          if f.endswith(".mcool")])
    cell_types = [f.replace(".mcool", "") for f in mcool_files]
    K = len(cell_types)
    chroms = [f"chr{i}" for i in range(1, 20)]

    print(f"=== Split-half validation: {args.dataset} ===")
    print(f"  Cell types ({K}): {cell_types}")

    print("\nLoading pseudobulk contacts...")
    all_features = None
    all_values = []

    for ct_idx, (ct, mcf) in enumerate(zip(cell_types, mcool_files)):
        mcool_path = os.path.join(args.pseudobulk_dir, mcf)
        feat_df, vals = load_vectorized_contacts(
            mcool_path, args.resolution, chroms, args.max_distance)
        print(f"  {ct}: {len(feat_df)} features, {vals.sum():.0f} total contacts")

        if all_features is None:
            all_features = feat_df
            common_keys = set(map(tuple, feat_df[["chrom", "bin_i", "bin_j"]].values))
        else:
            current_keys = set(map(tuple, feat_df[["chrom", "bin_i", "bin_j"]].values))
            common_keys = common_keys | current_keys

    # Build common feature set
    common_list = sorted(common_keys)
    feat_df = pd.DataFrame(common_list, columns=["chrom", "bin_i", "bin_j"])
    N = len(feat_df)
    distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)
    key_to_idx = {k: i for i, k in enumerate(common_list)}

    print(f"\n  Common features: {N}")

    # Load all cell type values into common feature space
    ct_values = np.zeros((N, K))
    for ct_idx, (ct, mcf) in enumerate(zip(cell_types, mcool_files)):
        mcool_path = os.path.join(args.pseudobulk_dir, mcf)
        f_df, vals = load_vectorized_contacts(
            mcool_path, args.resolution, chroms, args.max_distance)
        for i, (_, row) in enumerate(f_df.iterrows()):
            key = (row["chrom"], row["bin_i"], row["bin_j"])
            if key in key_to_idx:
                ct_values[key_to_idx[key], ct_idx] = vals[i]

    all_split_results = []

    for split_idx in range(args.n_splits):
        split_seed = args.seed + split_idx
        rng = np.random.RandomState(split_seed)
        print(f"\n--- Split {split_idx} (seed={split_seed}) ---")

        # Split contacts for each cell type
        group_a = np.zeros((N, K))
        group_b = np.zeros((N, K))
        for ct_idx in range(K):
            ga, gb = split_contacts_poisson(ct_values[:, ct_idx], rng)
            group_a[:, ct_idx] = ga
            group_b[:, ct_idx] = gb

        print(f"  Group A total contacts: {group_a.sum():.0f}")
        print(f"  Group B total contacts: {group_b.sum():.0f}")

        # Split-half reproducibility baseline
        for ct_idx in range(K):
            nz = (group_a[:, ct_idx] > 0) & (group_b[:, ct_idx] > 0)
            if nz.sum() > 100:
                r_sh, _ = stats.pearsonr(
                    group_a[nz, ct_idx], group_b[nz, ct_idx])
            else:
                r_sh = np.nan
            print(f"  Split-half r ({cell_types[ct_idx]}): {r_sh:.4f}")

        # Generate mixtures from Group A
        mix_rng = np.random.RandomState(split_seed + 10000)
        X_mix, true_fracs = generate_mixtures(group_a, args.n_mix, 1.0, mix_rng)

        # Run RIPHAMMER
        import riphammer
        model = riphammer.MultibandNMF(
            n_components=K, max_iter=args.max_iter,
            random_state=split_seed, mode='single',
            normalize_h=True, normalize_bands=True,
        )
        model.fit(X_mix, distances, verbose=False)
        H = model.H_
        W = model.get_W_full()

        # Evaluate fraction estimation
        H_norm = normalize_H_colsum1(H).T
        perm, mc = hungarian_match_corr(H_norm, true_fracs)
        frac_metrics = compute_full_metrics(H_norm, true_fracs, perm)
        print(f"  Fraction MAE={frac_metrics['MAE']:.4f}, r={frac_metrics['mean_pearson_r']:.4f}")

        # Evaluate contact maps against Group B
        group_b_maps = [group_b[:, ct] for ct in range(K)]
        map_results = evaluate_maps(W, feat_df, group_b_maps, K, perm, chroms)

        if map_results:
            median_insul = np.nanmedian([r["insulation_r"] for r in map_results
                                        if r["insulation_r"] is not None])
            median_contact = np.nanmedian([r["contact_r"] for r in map_results
                                          if r["contact_r"] is not None])
            median_f1 = np.nanmedian([r["tad_f1"] for r in map_results
                                     if r["tad_f1"] is not None])
            median_mean_r = np.nanmedian([r["mean_map_r"] for r in map_results
                                         if r["mean_map_r"] is not None])
            print(f"  Map eval: contact_r={median_contact:.4f}, "
                  f"insul_r={median_insul:.4f}, F1={median_f1:.4f}, "
                  f"mean_map_r={median_mean_r:.4f}")

        for r in map_results:
            r["split"] = split_idx
            r["split_seed"] = split_seed
            r.update({f"frac_{k}": v for k, v in frac_metrics.items()
                      if not isinstance(v, list)})
        all_split_results.extend(map_results)

    # Save results
    df = pd.DataFrame(all_split_results)
    df.to_csv(os.path.join(args.outdir, "split_half_results.csv"), index=False)

    summary = df.groupby("split").agg({
        "contact_r": "median",
        "insulation_r": "median",
        "tad_f1": "median",
        "mean_map_r": "median",
    }).reset_index()
    summary.to_csv(os.path.join(args.outdir, "split_half_summary.csv"), index=False)

    print(f"\n=== Summary ===")
    print(summary.to_string(index=False))
    print(f"\n[saved] {args.outdir}/split_half_results.csv, split_half_summary.csv")


if __name__ == "__main__":
    main()
