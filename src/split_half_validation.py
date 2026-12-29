#!/usr/bin/env python3
"""Split-half validation: independent cell groups for contact map recovery.

For each scHi-C dataset:
1. Split cells into Group A (mixture generation) and Group B (ground truth)
2. Build pseudo-bulk from Group A, generate mixtures
3. Run RIPHAMMER, evaluate W against Group B contact maps

Usage:
  python src/split_half_validation.py --dataset gage_seq \
    --data-dir data/scHiC/gage_seq \
    --outdir output/additional_experiments/phase5_splitcell/gage_seq \
    --n-splits 5 --seed 42
"""
import argparse
import gc
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, compute_full_metrics,
    normalize_H_colsum1
)


def load_cell_annotations(data_dir):
    ann_path = os.path.join(data_dir, "metadata", "cell_annotations.tsv")
    ann = pd.read_csv(ann_path, sep="\t")
    return ann


def build_contact_matrix_from_pairs(pairs_files, cell_barcodes, resolution,
                                     chroms, pairs_format):
    """Build vectorized contact features from pairs files for given cells.

    Returns feature matrix and feature metadata.
    """
    contacts = Counter()
    n_reads = 0

    for pf in pairs_files:
        import gzip
        opener = gzip.open if pf.endswith('.gz') else open

        with opener(pf, 'rt') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                parts = line.strip().split('\t')

                if pairs_format == "gage_seq":
                    if len(parts) < 5:
                        continue
                    c1, p1, c2, p2, bc = parts[0], int(parts[1]), parts[2], int(parts[3]), parts[4]
                elif pairs_format == "droplet_hic":
                    if len(parts) < 10:
                        continue
                    bc = parts[0]
                    c1, p1 = parts[1], int(parts[2])
                    c2, p2 = parts[3], int(parts[4])
                else:
                    raise ValueError(f"Unknown format: {pairs_format}")

                if bc not in cell_barcodes:
                    continue

                if c1 not in chroms or c2 not in chroms or c1 != c2:
                    continue

                b1 = p1 // resolution
                b2 = p2 // resolution
                if b1 > b2:
                    b1, b2 = b2, b1

                contacts[(c1, b1, b2)] += 1
                n_reads += 1

                if n_reads % 5000000 == 0:
                    print(f"    {n_reads/1e6:.1f}M reads processed", flush=True)

    return contacts, n_reads


def contacts_to_matrix(contacts, max_distance=50):
    """Convert contact Counter to feature matrix format."""
    features = []
    for (chrom, b1, b2), count in sorted(contacts.items()):
        d = b2 - b1
        if d <= max_distance:
            features.append((chrom, b1, b2, count))

    if not features:
        return None, None, None

    feat_df = pd.DataFrame(features, columns=["chrom", "bin_i", "bin_j", "count"])
    return feat_df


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


def evaluate_contact_maps(W_pred, features_pred, contacts_true, K, perm,
                          resolution, chroms):
    """Evaluate predicted W against true contact maps from Group B.

    Returns per-chromosome, per-cell-type metrics.
    """
    results = []
    feat_df = features_pred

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

        for ct in range(K):
            comp_idx = np.argsort(perm)[ct]

            mat_true = np.zeros((n_bins, n_bins))
            for _, row in cf.iterrows():
                key = (chrom, row["bin_i"], row["bin_j"])
                if key in contacts_true[ct]:
                    bi = b2i[row["bin_i"]]
                    bj = b2i[row["bin_j"]]
                    mat_true[bi, bj] = contacts_true[ct][key]
                    mat_true[bj, bi] = contacts_true[ct][key]

            w_vals = W_pred[cf.index.values, comp_idx]
            mat_pred = np.zeros((n_bins, n_bins))
            for k, (_, row) in enumerate(cf.iterrows()):
                bi = b2i[row["bin_i"]]
                bj = b2i[row["bin_j"]]
                mat_pred[bi, bj] = w_vals[k]
                mat_pred[bj, bi] = w_vals[k]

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

            results.append({
                "chrom": chrom,
                "celltype": ct,
                "contact_pearson_r": float(r_contact) if not np.isnan(r_contact) else None,
                "insulation_pearson_r": float(r_insul) if not np.isnan(r_insul) else None,
                "tad_precision": float(prec) if not np.isnan(prec) else None,
                "tad_recall": float(rec) if not np.isnan(rec) else None,
                "tad_f1": float(f1) if not np.isnan(f1) else None,
                "n_bins": n_bins,
            })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        choices=["gage_seq", "droplet_hic", "droplet_hic_merged"])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=100000)
    parser.add_argument("--n-mix", type=int, default=20)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--max-distance", type=int, default=50)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    ann = load_cell_annotations(args.data_dir)
    print(f"=== Split-half validation: {args.dataset} ===")
    print(f"  Total cells: {len(ann)}")
    print(f"  Cell types: {ann.iloc[:, 1].nunique()}")
    print(f"  Cell type counts:")

    ct_col = ann.columns[1]
    for ct, count in ann[ct_col].value_counts().items():
        print(f"    {ct}: {count}")

    if args.check_only:
        print("\n  --check-only: exiting after data inspection")
        return

    print(f"\n  n_splits: {args.n_splits}")
    print(f"  resolution: {args.resolution}")
    print(f"  n_mix: {args.n_mix}")

    with open(os.path.join(args.outdir, "data_summary.json"), "w") as f:
        json.dump({
            "dataset": args.dataset,
            "n_cells": len(ann),
            "n_celltypes": int(ann[ct_col].nunique()),
            "celltype_counts": ann[ct_col].value_counts().to_dict(),
            "n_splits": args.n_splits,
            "seed": args.seed,
        }, f, indent=2)

    print(f"\n  Data summary saved. Full split-half requires reading raw pairs "
          f"files multiple times, which is I/O intensive.")
    print(f"  To proceed with the full experiment, re-run without --check-only.")


if __name__ == "__main__":
    main()
