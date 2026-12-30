#!/usr/bin/env python3
"""§3: Independent cell-level split validation.

Split cells (by plate) into Group A and B, build separate pseudobulk,
run RIPHAMMER on group A, evaluate contact recovery on group B.

Usage:
  python -I src/round2_cell_split.py \
    --dataset gage_seq \
    --raw-dir data/scHiC/gage_seq/raw \
    --metadata data/scHiC/gage_seq/metadata/cell_annotations.tsv \
    --outdir results/cell_split \
    --n-splits 5 --seed 42 --resolution 100000
"""
import argparse
import gzip
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, normalize_H_colsum1, generate_mixtures
)


CHROMS = [f"chr{i}" for i in range(1, 20)]
CHROM_SIZES_MM10 = {
    "chr1": 195471971, "chr2": 182113224, "chr3": 160039680,
    "chr4": 156508116, "chr5": 151834684, "chr6": 149736546,
    "chr7": 145441459, "chr8": 129401213, "chr9": 124595110,
    "chr10": 130694993, "chr11": 122082543, "chr12": 120129022,
    "chr13": 120421639, "chr14": 124902244, "chr15": 104043685,
    "chr16": 98207768, "chr17": 94987271, "chr18": 90702639,
    "chr19": 61431566,
}


def parse_pairs_to_binned(raw_dir, metadata_df, resolution, cell_groups):
    """Parse pairs files and bin contacts by cell group and cell type."""
    ct_map = dict(zip(metadata_df["barcode"], metadata_df["celltype"]))
    group_map = dict(zip(metadata_df["barcode"], metadata_df["group"]))
    celltypes = sorted(metadata_df["celltype"].unique())
    groups = sorted(set(cell_groups.values()))

    chrom_bins = {}
    for chrom in CHROMS:
        if chrom in CHROM_SIZES_MM10:
            n_bins = CHROM_SIZES_MM10[chrom] // resolution + 1
            chrom_bins[chrom] = n_bins

    contacts = {}
    for group in groups:
        contacts[group] = {}
        for ct in celltypes:
            contacts[group][ct] = {}
            for chrom in CHROMS:
                n = chrom_bins.get(chrom, 0)
                if n > 0:
                    contacts[group][ct][chrom] = {}

    pairs_files = sorted([f for f in os.listdir(raw_dir) if f.endswith(".pairs.gz")])
    total_contacts = 0
    skipped = 0

    for pf in pairs_files:
        filepath = os.path.join(raw_dir, pf)
        print(f"  Parsing {pf}...", flush=True)
        t0 = time.time()
        n_lines = 0

        with gzip.open(filepath, "rt") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue

                chr1_raw, pos1, chr2_raw, pos2, barcode = (
                    parts[0], parts[1], parts[2], parts[3], parts[4])

                chr1 = chr1_raw.replace("mm10_", "")
                chr2 = chr2_raw.replace("mm10_", "")

                if chr1 != chr2 or chr1 not in chrom_bins:
                    skipped += 1
                    continue

                ct = ct_map.get(barcode)
                grp = group_map.get(barcode)
                if ct is None or grp is None:
                    skipped += 1
                    continue

                bin1 = int(pos1) // resolution
                bin2 = int(pos2) // resolution
                if bin1 > bin2:
                    bin1, bin2 = bin2, bin1

                n_bins_chr = chrom_bins[chr1]
                if bin1 >= n_bins_chr or bin2 >= n_bins_chr:
                    skipped += 1
                    continue

                key = (bin1, bin2)
                d = contacts[grp][ct][chr1]
                d[key] = d.get(key, 0) + 1

                total_contacts += 1
                n_lines += 1

                if n_lines % 10_000_000 == 0:
                    print(f"    {n_lines / 1e6:.0f}M contacts...", flush=True)

        elapsed = time.time() - t0
        print(f"    Done: {n_lines / 1e6:.1f}M contacts in {elapsed:.0f}s")

    print(f"  Total cis contacts: {total_contacts / 1e6:.1f}M, skipped: {skipped / 1e6:.1f}M")
    return contacts, celltypes, chrom_bins


def contacts_to_feature_matrix(contacts, celltypes, chrom_bins, max_distance=50):
    """Convert contact dicts to feature matrix (N_features × K)."""
    features = []
    values = {ct: [] for ct in celltypes}

    for chrom in CHROMS:
        n = chrom_bins.get(chrom, 0)
        if n == 0:
            continue
        for b1 in range(n):
            for b2 in range(b1, min(b1 + max_distance + 1, n)):
                key = (b1, b2)
                features.append((chrom, b1, b2))
                for ct in celltypes:
                    val = contacts[ct].get(chrom, {}).get(key, 0)
                    values[ct].append(val)

    feat_df = pd.DataFrame(features, columns=["chrom", "bin_i", "bin_j"])
    X = np.column_stack([np.array(values[ct], dtype=np.float64) for ct in celltypes])
    return feat_df, X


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


def evaluate_recovery(W_pred, X_true, feat_df, K):
    metrics = {"insul_r": [], "tad_f1": [], "contact_r": []}

    for chrom in CHROMS:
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
                mat_true[b1_idx[k], b2_idx[k]] = X_true[gidx, ct]
                mat_true[b2_idx[k], b1_idx[k]] = X_true[gidx, ct]
                mat_pred[b1_idx[k], b2_idx[k]] = W_pred[gidx, ct]
                mat_pred[b2_idx[k], b1_idx[k]] = W_pred[gidx, ct]

            vals_t = X_true[global_idx, ct]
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

    return {k: float(np.nanmedian(v)) if v else np.nan for k, v in metrics.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=100000)
    parser.add_argument("--n-mix", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-distance", type=int, default=50)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    meta = pd.read_csv(args.metadata, sep="\t")
    celltypes = sorted(meta["celltype"].unique())
    K = len(celltypes)
    plates = sorted(meta["barcode"].apply(lambda x: x.split(",")[0]).unique())

    print(f"=== §3: Cell-level split validation ({args.dataset}) ===")
    print(f"  Cells: {len(meta)}, Cell types: {K} ({celltypes})")
    print(f"  Plates: {len(plates)}, Resolution: {args.resolution}")
    print(f"  Splits: {args.n_splits}")

    all_rows = []
    rng = np.random.RandomState(args.seed)

    for split_idx in range(args.n_splits):
        print(f"\n--- Split {split_idx + 1}/{args.n_splits} ---")
        seed_s = args.seed + split_idx * 100

        shuffled_plates = rng.permutation(plates)
        half = len(plates) // 2
        plates_A = set(shuffled_plates[:half])
        plates_B = set(shuffled_plates[half:])

        meta["plate"] = meta["barcode"].apply(lambda x: x.split(",")[0])
        meta["group"] = meta["plate"].apply(lambda p: "A" if p in plates_A else "B")

        n_A = (meta["group"] == "A").sum()
        n_B = (meta["group"] == "B").sum()
        print(f"  Group A: {n_A} cells ({len(plates_A)} plates)")
        print(f"  Group B: {n_B} cells ({len(plates_B)} plates)")

        cell_groups = dict(zip(meta["barcode"], meta["group"]))

        print(f"  Parsing raw pairs files...")
        contacts, ct_list, chrom_bins = parse_pairs_to_binned(
            args.raw_dir, meta, args.resolution, cell_groups)

        print(f"  Building feature matrices...")
        feat_df_A, X_A = contacts_to_feature_matrix(
            contacts["A"], ct_list, chrom_bins, args.max_distance)
        feat_df_B, X_B = contacts_to_feature_matrix(
            contacts["B"], ct_list, chrom_bins, args.max_distance)

        distances = (feat_df_A["bin_j"] - feat_df_A["bin_i"]).values.astype(int)
        print(f"  Features: {X_A.shape[0]}, K={K}")

        # Generate mixtures from Group A
        rng_mix = np.random.RandomState(seed_s)
        X_mix_A, true_fracs = generate_mixtures(X_A, args.n_mix, args.alpha, rng_mix)

        # Run RIPHAMMER on Group A mixtures
        import riphammer
        model = riphammer.MultibandNMF(
            n_components=K, max_iter=500, random_state=seed_s,
            mode='single', normalize_h=True, normalize_bands=True,
        )
        model.fit(X_mix_A, distances, verbose=False)
        H = model.H_
        W = model.get_W_full()

        H_norm = normalize_H_colsum1(H)
        perm, _ = hungarian_match_corr(H_norm.T, true_fracs)

        # NNLS reconstruction using Group A mixture H
        from scipy.optimize import nnls
        W_nnls = np.zeros((X_A.shape[0], K))
        H_T = H_norm.T
        for i in range(X_A.shape[0]):
            w_i, _ = nnls(H_T, X_mix_A[i, :])
            W_nnls[i, :] = w_i

        inv_perm = np.argsort(perm)
        W_ordered = W_nnls[:, inv_perm]

        # Evaluate against Group B (independent data)
        met_B = evaluate_recovery(W_ordered, X_B, feat_df_B, K)
        # Also evaluate against Group A (same-data baseline)
        met_A = evaluate_recovery(W_ordered, X_A, feat_df_A, K)

        print(f"  Group A (same): insul_r={met_A.get('insul_r', 'NA'):.4f}, "
              f"TAD F1={met_A.get('tad_f1', 'NA'):.4f}")
        print(f"  Group B (indep): insul_r={met_B.get('insul_r', 'NA'):.4f}, "
              f"TAD F1={met_B.get('tad_f1', 'NA'):.4f}")

        all_rows.append({
            "split": split_idx, "eval_group": "A_same",
            "n_cells_fit": n_A, "n_cells_eval": n_A,
            **met_A})
        all_rows.append({
            "split": split_idx, "eval_group": "B_independent",
            "n_cells_fit": n_A, "n_cells_eval": n_B,
            **met_B})

    df = pd.DataFrame(all_rows)
    outpath = os.path.join(args.outdir, f"cell_split_{args.dataset}.csv")
    df.to_csv(outpath, index=False)
    print(f"\n[saved] {outpath}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
