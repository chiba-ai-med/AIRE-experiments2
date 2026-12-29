#!/usr/bin/env python3
"""Unified THUNDER vs RIPHAMMER vs Standard NMF comparison.

Three evaluation modes:
  A: Native output (each method's standard fraction estimate)
  B: Common column-sum normalization + Hungarian matching
  C: Common NNLS calibration using pure samples

Also computes auto pure-separation metrics (replacing hardcoded values).

Usage:
  python src/thunder_unified_comparison.py --sim-dir output/simulation_100000 \
    --nmf-dir output/nmf_simulation_100000 \
    --outdir output/additional_experiments/thunder_unified
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, nnls_calibrate, auto_pure_separation,
    normalize_H_colsum1
)


def load_data(sim_dir, nmf_dir):
    """Load all method outputs."""
    X = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    true_frac = np.loadtxt(os.path.join(sim_dir, "true_fractions.tsv"),
                           delimiter="\t", skiprows=1)
    true_frac_df = pd.read_csv(os.path.join(sim_dir, "true_fractions.tsv"),
                               sep="\t", index_col=0)

    H_riph = np.loadtxt(os.path.join(nmf_dir, "H_nmf_k4.tsv"))
    W_riph = np.loadtxt(os.path.join(nmf_dir, "W_nmf_k4.tsv"))

    from sklearn.decomposition import NMF
    model = NMF(n_components=4, init="random", random_state=42, max_iter=500)
    W_std = model.fit_transform(np.maximum(X, 0))
    H_std = model.components_

    thunder_H_df = pd.read_csv(
        os.path.join(sim_dir, "thunder_H_fullgenome_v2.tsv"),
        sep="\t", index_col=0)
    H_thunder = thunder_H_df.values.T  # (K, M)

    thunder_W_df = pd.read_csv(
        os.path.join(sim_dir, "thunder_W_fullgenome_v2.tsv"), sep="\t")
    W_thunder = thunder_W_df.iloc[:, 1:].values
    thunder_features = thunder_W_df["feature_name"].values

    return {
        "X": X,
        "true_frac": true_frac,
        "true_frac_df": true_frac_df,
        "H_riph": H_riph, "W_riph": W_riph,
        "H_std": H_std, "W_std": W_std,
        "H_thunder": H_thunder, "W_thunder": W_thunder,
        "thunder_features": thunder_features,
    }


def evaluate_all_modes(data, outdir):
    """Run evaluation A/B/C for all methods."""
    true_frac = data["true_frac"]  # (6, 4) or (6, 3+index)
    K = 4
    pure_indices = list(range(K))
    mix_indices = list(range(K, 10))

    methods = {
        "RIPHAMMER": data["H_riph"],
        "StdNMF": data["H_std"],
        "THUNDER": data["H_thunder"],
    }

    all_results = {}

    # === Evaluation A: Native output ===
    print("\n=== Evaluation A: Native output ===")
    for name, H in methods.items():
        H_norm = normalize_H_colsum1(H)

        if name == "THUNDER":
            H_mix = H_norm[:, mix_indices].T
        else:
            # RIPHAMMER and StdNMF use NNLS with pure samples (original behavior)
            fracs = nnls_calibrate(H, pure_indices)
            H_mix = fracs

        perm, mc = hungarian_match_corr(H_mix, true_frac)
        metrics = compute_full_metrics(H_mix, true_frac, perm)

        perm_mae = hungarian_match_mae(H_mix, true_frac)
        metrics_mae = compute_full_metrics(H_mix, true_frac, perm_mae)
        metrics["MAE_by_mae_perm"] = metrics_mae["MAE"]

        ps = auto_pure_separation(H_norm[:, pure_indices].T, K)
        metrics["pure_separation"] = ps

        all_results[f"A_{name}"] = metrics
        print(f"  {name}: MAE={metrics['MAE']:.4f}, r={metrics['mean_pearson_r']:.4f}")

    # === Evaluation B: Common normalization (no NNLS) ===
    print("\n=== Evaluation B: Common normalization ===")
    for name, H in methods.items():
        H_norm = normalize_H_colsum1(H)
        H_mix = H_norm[:, mix_indices].T

        perm, mc = hungarian_match_corr(H_mix, true_frac)
        metrics = compute_full_metrics(H_mix, true_frac, perm)
        perm_mae = hungarian_match_mae(H_mix, true_frac)
        metrics["MAE_by_mae_perm"] = compute_full_metrics(
            H_mix, true_frac, perm_mae)["MAE"]

        ps = auto_pure_separation(H_norm[:, pure_indices].T, K)
        metrics["pure_separation"] = ps

        all_results[f"B_{name}"] = metrics
        print(f"  {name}: MAE={metrics['MAE']:.4f}, r={metrics['mean_pearson_r']:.4f}")

    # === Evaluation C: Common NNLS calibration ===
    print("\n=== Evaluation C: Common NNLS calibration ===")
    for name, H in methods.items():
        fracs = nnls_calibrate(H, pure_indices)
        perm, mc = hungarian_match_corr(fracs, true_frac)
        metrics = compute_full_metrics(fracs, true_frac, perm)
        perm_mae = hungarian_match_mae(fracs, true_frac)
        metrics["MAE_by_mae_perm"] = compute_full_metrics(
            fracs, true_frac, perm_mae)["MAE"]

        H_norm = normalize_H_colsum1(H)
        ps = auto_pure_separation(H_norm[:, pure_indices].T, K)
        metrics["pure_separation"] = ps

        # H_pure condition number
        H_pure = H[:, pure_indices]
        try:
            cond = float(np.linalg.cond(H_pure))
        except Exception:
            cond = float("inf")
        svd_vals = np.linalg.svd(H_pure, compute_uv=False)
        metrics["H_pure_cond"] = cond
        metrics["H_pure_svd"] = svd_vals.tolist()
        metrics["H_pure_rank"] = int(np.sum(svd_vals > 1e-10))

        all_results[f"C_{name}"] = metrics
        print(f"  {name}: MAE={metrics['MAE']:.4f}, r={metrics['mean_pearson_r']:.4f}, "
              f"cond={cond:.1f}")

    # === NNLS contact map reconstruction ===
    print("\n=== NNLS Contact Map Reconstruction ===")
    X = data["X"]
    for name, H in methods.items():
        H_norm_for_recon = H / (H.sum(axis=0, keepdims=True) + 1e-10)
        W_nnls = np.zeros((X.shape[0], K))
        for i in range(X.shape[0]):
            x_i = X[i, :]
            for k in range(K):
                w_ik, _ = nnls(H_norm_for_recon.T, x_i)
                W_nnls[i, :] = w_ik
                break

        all_results[f"NNLS_recon_{name}"] = {
            "W_nnls_shape": list(W_nnls.shape),
            "W_nnls_nonzero_frac": float(np.mean(W_nnls > 0)),
        }
        print(f"  {name}: NNLS W shape={W_nnls.shape}, "
              f"nonzero={np.mean(W_nnls > 0):.3f}")

    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--nmf-dir", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading data...")
    data = load_data(args.sim_dir, args.nmf_dir)

    results = evaluate_all_modes(data, args.outdir)

    # Serialize
    serializable = {}
    for k, v in results.items():
        s = {}
        for kk, vv in v.items():
            if isinstance(vv, (np.floating, np.integer)):
                s[kk] = float(vv)
            elif isinstance(vv, np.ndarray):
                s[kk] = vv.tolist()
            elif isinstance(vv, dict):
                s[kk] = {kkk: (float(vvv) if isinstance(vvv, (np.floating, np.integer))
                               else vvv)
                         for kkk, vvv in vv.items()}
            else:
                s[kk] = vv
        serializable[k] = s

    with open(os.path.join(args.outdir, "unified_results.json"), "w") as f:
        json.dump(serializable, f, indent=2)

    # Summary table
    rows = []
    for key, metrics in results.items():
        if key.startswith("NNLS_recon_"):
            continue
        parts = key.split("_", 1)
        eval_mode = parts[0]
        method = parts[1]
        rows.append({
            "evaluation": eval_mode,
            "method": method,
            "MAE": metrics.get("MAE"),
            "RMSE": metrics.get("RMSE"),
            "mean_r": metrics.get("mean_pearson_r"),
            "mean_rho": metrics.get("mean_spearman_rho"),
            "MAE_by_mae_perm": metrics.get("MAE_by_mae_perm"),
            "n_unique_dominant": metrics.get("pure_separation", {}).get("n_unique_dominant"),
            "max_coeff_min": metrics.get("pure_separation", {}).get("max_coefficient_min"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.outdir, "summary.csv"), index=False)
    print(f"\n{df.to_string(index=False)}")
    print(f"\n[saved] {args.outdir}/summary.csv, unified_results.json")


if __name__ == "__main__":
    main()
