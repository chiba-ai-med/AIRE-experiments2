#!/usr/bin/env python3
"""Reference-free NMF comparison + normalization ablation study.

Runs RIPHAMMER under multiple conditions:
  Condition A: Pure + Mix, NNLS calibration (semi-supervised)
  Condition B: Pure + Mix, no NNLS (unsupervised with pure in input)
  Condition C: Mix only, reference-free

Normalization ablation (on Condition C):
  raw: No normalization
  global_l1: Global L1 normalization per sample
  band_l1: Distance-band L1 normalization (default RIPHAMMER)
  random_band: Random band assignment + L1 normalization
  chrom_l1: Chromosome-wise L1 normalization
  coarse_2: Coarse distance bands (2-bin groups)
  coarse_5: Coarse distance bands (5-bin groups)
  coarse_10: Coarse distance bands (10-bin groups)

Usage:
  python src/run_reffree_ablation.py --sim-dir output/simulation_100000 \
    --outdir output/additional_experiments/phase3_reffree \
    --n-repeats 10 --seed 42
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, nnls_calibrate, auto_pure_separation,
    normalize_H_colsum1, generate_mixtures
)


def run_riphammer(X, distances, K, seed=42, max_iter=500,
                  normalize_bands=True, normalize_h=True, mode='single'):
    import riphammer
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=max_iter, random_state=seed,
        mode=mode, normalize_h=normalize_h, normalize_bands=normalize_bands,
    )
    model.fit(X, distances, verbose=False)
    return model.H_, model.get_W_full(), model.reconstruction_error_


def run_stdnmf(X, K, seed=42, max_iter=500):
    from sklearn.decomposition import NMF
    model = NMF(n_components=K, init="random", random_state=seed, max_iter=max_iter)
    W = model.fit_transform(np.maximum(X, 0))
    H = model.components_
    return H, W, model.reconstruction_err_


def custom_normalize(X, distances, method, feat_df=None, rng=None, coarse_width=1):
    """Apply custom normalization to X.

    Returns normalized X and effective distances for band grouping.
    """
    N, M = X.shape

    if method == "raw":
        return X.copy(), distances

    elif method == "global_l1":
        X_norm = X.copy()
        col_sums = X_norm.sum(axis=0)
        col_sums[col_sums == 0] = 1.0
        X_norm /= col_sums[np.newaxis, :]
        return X_norm, distances

    elif method == "band_l1":
        return X.copy(), distances

    elif method == "random_band":
        unique_d = np.unique(distances)
        band_sizes = {d: np.sum(distances == d) for d in unique_d}
        all_indices = np.arange(N)
        shuffled = rng.permutation(all_indices)
        fake_distances = np.zeros(N, dtype=int)
        offset = 0
        for d in sorted(unique_d):
            sz = band_sizes[d]
            fake_distances[shuffled[offset:offset + sz]] = d
            offset += sz
        X_norm = X.copy()
        for d in unique_d:
            idx = np.where(fake_distances == d)[0]
            Xd = X_norm[idx, :]
            cs = Xd.sum(axis=0)
            cs[cs == 0] = 1.0
            X_norm[idx, :] = Xd / cs[np.newaxis, :]
        return X_norm, fake_distances

    elif method == "chrom_l1":
        if feat_df is None:
            raise ValueError("feat_df required for chrom_l1")
        X_norm = X.copy()
        for chrom in feat_df["chrom"].unique():
            idx = feat_df.index[feat_df["chrom"] == chrom].values
            Xd = X_norm[idx, :]
            cs = Xd.sum(axis=0)
            cs[cs == 0] = 1.0
            X_norm[idx, :] = Xd / cs[np.newaxis, :]
        return X_norm, distances

    elif method.startswith("coarse_"):
        width = coarse_width
        coarse_d = distances // width
        X_norm = X.copy()
        for d in np.unique(coarse_d):
            idx = np.where(coarse_d == d)[0]
            Xd = X_norm[idx, :]
            cs = Xd.sum(axis=0)
            cs[cs == 0] = 1.0
            X_norm[idx, :] = Xd / cs[np.newaxis, :]
        return X_norm, coarse_d

    else:
        raise ValueError(f"Unknown method: {method}")


def run_single_condition(X_input, distances, K, seed, max_iter,
                         normalize_bands, true_frac, pure_indices=None,
                         nnls_calibrate_flag=False):
    """Run RIPHAMMER + Standard NMF on a single condition, return metrics."""
    results = {}

    # RIPHAMMER
    t0 = time.time()
    H_r, W_r, err_r = run_riphammer(
        X_input, distances, K, seed=seed, max_iter=max_iter,
        normalize_bands=normalize_bands)
    t_r = time.time() - t0

    # Standard NMF (no band normalization, using same X)
    t0 = time.time()
    H_s, W_s, err_s = run_stdnmf(X_input, K, seed=seed, max_iter=max_iter)
    t_s = time.time() - t0

    for method_name, H, W, elapsed in [
        ("RIPHAMMER", H_r, W_r, t_r),
        ("StdNMF", H_s, W_s, t_s),
    ]:
        H_norm = normalize_H_colsum1(H)

        if nnls_calibrate_flag and pure_indices is not None:
            mix_fracs = nnls_calibrate(H, pure_indices)
            perm, mc = hungarian_match_corr(mix_fracs, true_frac)
            metrics = compute_full_metrics(mix_fracs, true_frac, perm)
        else:
            if pure_indices is not None:
                mix_indices = [i for i in range(H.shape[1])
                               if i not in pure_indices]
                H_mix = H_norm[:, mix_indices].T  # (M_mix, K)
            else:
                H_mix = H_norm.T  # (M, K)

            perm, mc = hungarian_match_corr(H_mix, true_frac)
            metrics = compute_full_metrics(H_mix, true_frac, perm)

            perm_mae = hungarian_match_mae(H_mix, true_frac)
            metrics_mae = compute_full_metrics(H_mix, true_frac, perm_mae)
            metrics["MAE_by_mae_perm"] = metrics_mae["MAE"]

        if pure_indices is not None:
            pure_H = H_norm[:, pure_indices].T
            ps = auto_pure_separation(pure_H, K)
        else:
            ps = auto_pure_separation(H_norm.T, K)

        metrics["pure_separation"] = ps
        metrics["elapsed_seconds"] = elapsed
        metrics["reconstruction_error"] = float(err_r if method_name == "RIPHAMMER" else err_s)
        results[method_name] = metrics

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--M-values", default="6,10,20,40")
    parser.add_argument("--alphas", default="0.5,1.0,5.0")
    parser.add_argument("--run-ablation", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    X_full = np.load(os.path.join(args.sim_dir, "X_bulk.npy"))
    feat_df = pd.read_csv(os.path.join(args.sim_dir, "features.tsv"),
                          sep="\t", header=None, names=["chrom", "bin_i", "bin_j"])
    distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)

    N = X_full.shape[0]
    K = 4
    pure_X = X_full[:, :K]  # (N, 4) pure samples

    M_values = [int(x) for x in args.M_values.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]
    n_repeats = args.n_repeats

    if args.debug:
        M_values = [6]
        alphas = [1.0]
        n_repeats = 2

    print(f"=== Reference-free + Ablation Experiment ===")
    print(f"  N={N}, K={K}")
    print(f"  M values: {M_values}")
    print(f"  alphas: {alphas}")
    print(f"  n_repeats: {n_repeats}")
    print(f"  seed: {args.seed}")

    all_results = []

    # === Condition A: Semi-supervised (existing setup) ===
    print("\n--- Condition A: Semi-supervised (pure + mix, NNLS) ---")
    true_frac_orig = pd.read_csv(
        os.path.join(args.sim_dir, "true_fractions.tsv"), sep="\t", index_col=0)
    true_mat_orig = np.loadtxt(
        os.path.join(args.sim_dir, "true_fractions.tsv"),
        delimiter="\t", skiprows=1)

    res_A = run_single_condition(
        X_full, distances, K, seed=args.seed, max_iter=args.max_iter,
        normalize_bands=True, true_frac=true_mat_orig,
        pure_indices=list(range(K)), nnls_calibrate_flag=True)
    for method, metrics in res_A.items():
        row = {"condition": "A_semisupervised", "method": method,
               "M": 6, "alpha": "original", "repeat": 0, **metrics}
        all_results.append(row)
    print(f"  RIPHAMMER MAE={res_A['RIPHAMMER']['MAE']:.4f}, "
          f"StdNMF MAE={res_A['StdNMF']['MAE']:.4f}")

    # === Condition B: Unsupervised with pure in input, no NNLS ===
    print("\n--- Condition B: Unsupervised with pure in input ---")
    res_B = run_single_condition(
        X_full, distances, K, seed=args.seed, max_iter=args.max_iter,
        normalize_bands=True, true_frac=true_mat_orig,
        pure_indices=list(range(K)), nnls_calibrate_flag=False)
    for method, metrics in res_B.items():
        row = {"condition": "B_unsup_with_pure", "method": method,
               "M": 6, "alpha": "original", "repeat": 0, **metrics}
        all_results.append(row)
    print(f"  RIPHAMMER MAE={res_B['RIPHAMMER']['MAE']:.4f}, "
          f"StdNMF MAE={res_B['StdNMF']['MAE']:.4f}")

    # === Condition C: Reference-free (mix only) ===
    print(f"\n--- Condition C: Reference-free (mix only) ---")
    for M in M_values:
        for alpha in alphas:
            for rep in range(n_repeats):
                rep_seed = args.seed + rep * 1000 + int(alpha * 100) + M
                rep_rng = np.random.RandomState(rep_seed)

                X_mix, fracs = generate_mixtures(pure_X, M, alpha, rep_rng)

                res_C = run_single_condition(
                    X_mix, distances, K,
                    seed=rep_seed, max_iter=args.max_iter,
                    normalize_bands=True, true_frac=fracs,
                    pure_indices=None, nnls_calibrate_flag=False)

                for method, metrics in res_C.items():
                    row = {"condition": "C_reffree", "method": method,
                           "M": M, "alpha": alpha, "repeat": rep,
                           "seed": rep_seed, **metrics}
                    all_results.append(row)

                if rep == 0:
                    print(f"  M={M}, alpha={alpha}: "
                          f"RIPHAMMER MAE={res_C['RIPHAMMER']['MAE']:.4f}, "
                          f"StdNMF MAE={res_C['StdNMF']['MAE']:.4f}")
            print(f"  M={M}, alpha={alpha}: {n_repeats} repeats done")

    # === Ablation study (Condition C baseline, M=20, alpha=1.0) ===
    if args.run_ablation:
        print(f"\n--- Ablation Study ---")
        abl_M = 20
        abl_alpha = 1.0
        ablation_methods = [
            ("raw", {}),
            ("global_l1", {}),
            ("band_l1", {}),
            ("random_band", {}),
            ("chrom_l1", {}),
            ("coarse_2", {"coarse_width": 2}),
            ("coarse_5", {"coarse_width": 5}),
            ("coarse_10", {"coarse_width": 10}),
        ]

        for abl_rep in range(n_repeats):
            abl_seed = args.seed + abl_rep * 1000 + 999
            abl_rng = np.random.RandomState(abl_seed)
            X_mix, fracs = generate_mixtures(pure_X, abl_M, abl_alpha, abl_rng)

            for abl_name, abl_kwargs in ablation_methods:
                if abl_name == "band_l1":
                    norm_bands = True
                    X_input = X_mix
                    d_input = distances
                elif abl_name in ("raw", "global_l1", "chrom_l1"):
                    norm_bands = False
                    X_input, d_input = custom_normalize(
                        X_mix, distances, abl_name,
                        feat_df=feat_df, rng=abl_rng)
                elif abl_name == "random_band":
                    norm_bands = False
                    for rb_seed in range(3):
                        rb_rng = np.random.RandomState(abl_seed + rb_seed + 10000)
                        X_rb, d_rb = custom_normalize(
                            X_mix, distances, "random_band", rng=rb_rng)
                        H_rb, W_rb, err_rb = run_riphammer(
                            X_rb, d_rb, K, seed=abl_seed,
                            max_iter=args.max_iter,
                            normalize_bands=False)
                        H_norm_rb = normalize_H_colsum1(H_rb).T
                        perm_rb, _ = hungarian_match_corr(H_norm_rb, fracs)
                        metrics_rb = compute_full_metrics(H_norm_rb, fracs, perm_rb)
                        row = {"condition": "ablation",
                               "method": f"random_band_seed{rb_seed}",
                               "M": abl_M, "alpha": abl_alpha,
                               "repeat": abl_rep, "seed": abl_seed,
                               "normalization": "random_band",
                               **metrics_rb}
                        all_results.append(row)
                    continue
                elif abl_name.startswith("coarse_"):
                    norm_bands = False
                    cw = abl_kwargs["coarse_width"]
                    X_input, d_input = custom_normalize(
                        X_mix, distances, abl_name, coarse_width=cw)
                else:
                    continue

                if abl_name != "random_band":
                    if abl_name == "band_l1":
                        H_a, W_a, err_a = run_riphammer(
                            X_input, d_input, K, seed=abl_seed,
                            max_iter=args.max_iter, normalize_bands=True)
                    else:
                        H_a, W_a, err_a = run_riphammer(
                            X_input, d_input, K, seed=abl_seed,
                            max_iter=args.max_iter, normalize_bands=False)

                    H_norm_a = normalize_H_colsum1(H_a).T
                    perm_a, _ = hungarian_match_corr(H_norm_a, fracs)
                    metrics_a = compute_full_metrics(H_norm_a, fracs, perm_a)
                    row = {"condition": "ablation", "method": "RIPHAMMER",
                           "M": abl_M, "alpha": abl_alpha,
                           "repeat": abl_rep, "seed": abl_seed,
                           "normalization": abl_name, **metrics_a}
                    all_results.append(row)

            if abl_rep == 0:
                print(f"  Ablation repeat {abl_rep} done")
        print(f"  Ablation: {n_repeats} repeats done")

        # Single vs multiband comparison
        print("\n--- Single vs Multiband ---")
        import tracemalloc
        for mode_name in ["single", "multiband"]:
            for sv_rep in range(min(n_repeats, 5)):
                sv_seed = args.seed + sv_rep * 1000 + 888
                sv_rng = np.random.RandomState(sv_seed)
                X_mix, fracs = generate_mixtures(pure_X, abl_M, abl_alpha, sv_rng)

                tracemalloc.start()
                t0 = time.time()
                H_sv, W_sv, err_sv = run_riphammer(
                    X_mix, distances, K, seed=sv_seed,
                    max_iter=args.max_iter, normalize_bands=True,
                    mode=mode_name)
                elapsed_sv = time.time() - t0
                _, peak_mem = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                H_norm_sv = normalize_H_colsum1(H_sv).T
                perm_sv, _ = hungarian_match_corr(H_norm_sv, fracs)
                metrics_sv = compute_full_metrics(H_norm_sv, fracs, perm_sv)
                metrics_sv["elapsed_seconds"] = elapsed_sv
                metrics_sv["peak_memory_MB"] = peak_mem / 1024 / 1024
                metrics_sv["reconstruction_error"] = float(err_sv)

                row = {"condition": "mode_comparison", "method": mode_name,
                       "M": abl_M, "alpha": abl_alpha,
                       "repeat": sv_rep, "seed": sv_seed, **metrics_sv}
                all_results.append(row)

            print(f"  {mode_name}: {min(n_repeats, 5)} repeats done")

    # Save all results
    flat_results = []
    for r in all_results:
        flat = {}
        for k, v in r.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, list):
                        for i, val in enumerate(vv):
                            flat[f"{k}_{kk}_{i}"] = val
                    else:
                        flat[f"{k}_{kk}"] = vv
            elif isinstance(v, list):
                for i, val in enumerate(v):
                    flat[f"{k}_{i}"] = val
            else:
                flat[k] = v
        flat_results.append(flat)

    df = pd.DataFrame(flat_results)
    out_csv = os.path.join(args.outdir, "results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\n[saved] {out_csv} ({len(df)} rows)")

    with open(os.path.join(args.outdir, "config.json"), "w") as f:
        json.dump({
            "sim_dir": args.sim_dir,
            "seed": args.seed,
            "n_repeats": n_repeats,
            "M_values": M_values,
            "alphas": alphas,
            "max_iter": args.max_iter,
            "run_ablation": args.run_ablation,
        }, f, indent=2)


if __name__ == "__main__":
    main()
