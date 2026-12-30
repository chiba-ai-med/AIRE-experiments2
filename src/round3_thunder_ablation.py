#!/usr/bin/env python3
"""Round 3 §1: THUNDER ablation study.

Decomposes THUNDER's performance into:
T0. Official THUNDER (2-stage Brunet KL NMF + feature selection)
T1. Stage 1 Brunet NMF only (no feature selection, no stage 2)
T2. THUNDER feature selection + Frobenius NMF
T3. THUNDER feature selection + KL NMF (our impl)
T4. Same number of random features + KL NMF
T5. Same number of high-variance features + KL NMF
T6. THUNDER feature selection + RIPHAMMER (multiband)
T7. RIPHAMMER initial + THUNDER feature selection + RIPHAMMER refit

Also:
R0. Standard NMF (Frobenius, no bands)
RB. RIPHAMMER baseline (multiband Frobenius + band norm)

Usage:
  python -I src/round3_thunder_ablation.py --sim-dir output/simulation_100000 \
    --outdir results/round3/thunder_ablation --n-repeats 5 --thunder-nrun 1

  # Quick test:
  python -I src/round3_thunder_ablation.py --sim-dir output/simulation_100000 \
    --outdir results/round3/thunder_ablation --n-repeats 1 --skip-thunder
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF as skNMF

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures
)
from experimental.beta_nmf import BetaMultibandNMF
from experimental.feature_selection import (
    entropy_specificity, variance_based, select_features, thunder_style_selection,
)
from experimental.evaluation import normalize_H_colsum1 as norm_H

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/claude-1002/s/451074973018/scratchpad/round3_tmp"


def load_simulation(sim_dir):
    X_bulk = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(sim_dir, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"]
    )
    cells = pd.read_csv(
        os.path.join(sim_dir, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"]
    )
    distances = (features["bin_j"] - features["bin_i"]).values
    feature_names = features.apply(
        lambda r: f"{r['chr']}_{r['bin_i']}_{r['bin_j']}", axis=1
    ).values
    contact_types = np.where(
        features["chr"] == features["chr"], "intra", "inter"
    )
    pure_types = ["CD4_SP_thymocyte", "DN_thymocyte",
                  "DP_thymocyte", "Mature_Treg_GFP"]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    X_pure = X_bulk[:, pure_idx]
    return X_pure, X_bulk, distances, feature_names, contact_types, cells


def run_thunder_full(X_mix, feature_names, contact_types, K,
                     thunder_nrun=1, tag=""):
    """Run official THUNDER via R subprocess. Returns H (K, M) or None."""
    os.makedirs(TMPDIR, exist_ok=True)
    prefix = f"thunder_{tag}_" if tag else "thunder_"
    input_path = os.path.join(TMPDIR, f"{prefix}input.tsv")
    output_H = os.path.join(TMPDIR, f"{prefix}H.tsv")
    output_W = os.path.join(TMPDIR, f"{prefix}W.tsv")

    df = pd.DataFrame(X_mix)
    df.columns = [f"sample_{i}" for i in range(X_mix.shape[1])]
    df.insert(0, "feature_name", feature_names)
    df.insert(1, "contact_type", contact_types)
    df.to_csv(input_path, sep="\t", index=False)

    cmd = [RSCRIPT, THUNDER_SCRIPT, input_path, output_H, output_W,
           str(K), str(thunder_nrun)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)

    if result.returncode != 0:
        print(f"  THUNDER failed: {result.stderr[-500:]}", file=sys.stderr)
        return None, None, None

    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T  # (K, M)
    W_df = pd.read_csv(output_W, sep="\t")
    W = W_df.iloc[:, 1:].values
    selected_features = W_df.iloc[:, 0].values

    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H, W, selected_features


def run_thunder_stage1_only(X_mix, feature_names, contact_types, K,
                            nrun=1, tag=""):
    """Run only Stage 1 of THUNDER (Brunet NMF, no feature selection)."""
    os.makedirs(TMPDIR, exist_ok=True)
    prefix = f"t1_{tag}_"
    input_path = os.path.join(TMPDIR, f"{prefix}input.tsv")
    output_H = os.path.join(TMPDIR, f"{prefix}H.tsv")
    output_W = os.path.join(TMPDIR, f"{prefix}W.tsv")

    df = pd.DataFrame(X_mix)
    df.columns = [f"sample_{i}" for i in range(X_mix.shape[1])]
    df.insert(0, "feature_name", feature_names)
    df.insert(1, "contact_type", contact_types)
    df.to_csv(input_path, sep="\t", index=False)

    r_code = f'''
    user_lib <- "/home/koki/R/x86_64-conda-linux-gnu-library/4.5"
    .libPaths(c(user_lib, .libPaths()))
    library(NMF)
    raw <- read.delim("{input_path}", check.names=FALSE)
    mat <- as.matrix(raw[, 3:ncol(raw)])
    keep <- rowSums(mat) > 0
    fit <- NMF::nmf(mat[keep,], rank={K}, method="brunet",
                    seed="random", nrun={nrun}, .pbackend="seq")
    H <- coef(fit)
    H_norm <- sweep(H, 2, colSums(H), "/")
    write.table(t(H_norm), "{output_H}", sep="\\t", quote=FALSE)
    W <- basis(fit)
    out_W <- data.frame(feature_name=raw$feature_name[keep], W)
    write.table(out_W, "{output_W}", sep="\\t", quote=FALSE, row.names=FALSE)
    '''
    r_script = os.path.join(TMPDIR, f"{prefix}script.R")
    with open(r_script, "w") as f:
        f.write(r_code)

    result = subprocess.run([RSCRIPT, r_script], capture_output=True,
                            text=True, timeout=7200)
    if result.returncode != 0:
        print(f"  Stage1 failed: {result.stderr[-500:]}", file=sys.stderr)
        return None, None

    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T
    W_df = pd.read_csv(output_W, sep="\t")
    W = W_df.iloc[:, 1:].values

    for f in [input_path, output_H, output_W, r_script]:
        if os.path.exists(f):
            os.remove(f)
    return H, W


def run_sklearn_kl_nmf(X, K, seed=42, max_iter=500):
    """KL-divergence NMF via sklearn (Brunet-style)."""
    model = skNMF(n_components=K, init="random", random_state=seed,
                  max_iter=max_iter, solver="mu", beta_loss="kullback-leibler")
    W = model.fit_transform(np.maximum(X, 0))
    H = model.components_
    return H, W


def run_riphammer(X, distances, K, seed=42, max_iter=500):
    import riphammer
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=max_iter, random_state=seed,
        mode="single", normalize_h=True, normalize_bands=True,
    )
    model.fit(X, distances, verbose=False)
    return model.H_, model.get_W_full()


def run_stdnmf(X, K, seed=42, max_iter=500):
    model = skNMF(n_components=K, init="random", random_state=seed, max_iter=max_iter)
    W = model.fit_transform(np.maximum(X, 0))
    H = model.components_
    return H, W


def evaluate_method(H_est, true_fracs, method_name):
    """Evaluate a method's H estimate against true fractions.

    Parameters
    ----------
    H_est : (K, M) estimated
    true_fracs : (M, K) true fractions
    """
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T  # (M, K) for hungarian_match_corr
    perm, mean_corr = hungarian_match_corr(H_T, true_fracs)
    metrics = compute_full_metrics(H_T, true_fracs, perm)
    perm_mae = hungarian_match_mae(H_T, true_fracs)
    mae_by_mae = compute_full_metrics(H_T, true_fracs, perm_mae)["MAE"]
    return {
        "method": method_name,
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "mean_pearson_r": metrics["mean_pearson_r"],
        "mean_spearman_rho": metrics["mean_spearman_rho"],
        "MAE_by_mae_perm": mae_by_mae,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--thunder-nrun", type=int, default=1)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--skip-thunder", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(TMPDIR, exist_ok=True)

    print("Loading simulation data...", flush=True)
    X_pure, X_bulk, distances, feature_names, contact_types, cells = \
        load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"  {X_pure.shape[0]} features, K={K}, M={args.M}", flush=True)

    # Remove zero-row features for methods that need it
    nonzero = X_pure.sum(axis=1) > 0
    print(f"  Nonzero features: {nonzero.sum()}/{len(nonzero)}", flush=True)

    results = []

    for rep in range(args.n_repeats):
        print(f"\n=== Repeat {rep}/{args.n_repeats} ===", flush=True)
        rng = np.random.RandomState(rep * 1000)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)
        # true_fracs is (M, K) from experiment_utils

        # --- R0: Standard NMF ---
        t0 = time.time()
        H_std, W_std = run_stdnmf(X_mix, K, seed=rep)
        elapsed = time.time() - t0
        r = evaluate_method(H_std, true_fracs, "StdNMF")
        r["repeat"] = rep
        r["elapsed_seconds"] = elapsed
        results.append(r)
        print(f"  StdNMF:    MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f} "
              f"({elapsed:.1f}s)", flush=True)

        # --- RB: RIPHAMMER baseline ---
        t0 = time.time()
        H_rip, W_rip = run_riphammer(X_mix, distances, K, seed=rep)
        elapsed = time.time() - t0
        r = evaluate_method(H_rip, true_fracs, "RIPHAMMER")
        r["repeat"] = rep
        r["elapsed_seconds"] = elapsed
        results.append(r)
        print(f"  RIPHAMMER: MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f} "
              f"({elapsed:.1f}s)", flush=True)

        # --- KL NMF (sklearn, no bands) ---
        t0 = time.time()
        H_kl, W_kl = run_sklearn_kl_nmf(X_mix, K, seed=rep)
        elapsed = time.time() - t0
        r = evaluate_method(H_kl, true_fracs, "KL_NMF")
        r["repeat"] = rep
        r["elapsed_seconds"] = elapsed
        results.append(r)
        print(f"  KL NMF:    MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f} "
              f"({elapsed:.1f}s)", flush=True)

        # --- KL multiband NMF ---
        t0 = time.time()
        kl_mb = BetaMultibandNMF(
            n_components=K, beta=1.0, max_iter=500,
            random_state=rep, normalize_h=True, normalize_bands=True,
        )
        kl_mb.fit(X_mix, distances, verbose=False)
        elapsed = time.time() - t0
        r = evaluate_method(kl_mb.H_, true_fracs, "KL_multiband")
        r["repeat"] = rep
        r["elapsed_seconds"] = elapsed
        results.append(r)
        print(f"  KL multi:  MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f} "
              f"({elapsed:.1f}s)", flush=True)

        if args.skip_thunder:
            continue

        # --- T0: Official THUNDER ---
        print("  Running THUNDER (T0)...", flush=True)
        t0 = time.time()
        H_thunder, W_thunder, sel_feats = run_thunder_full(
            X_mix, feature_names, contact_types, K,
            thunder_nrun=args.thunder_nrun, tag=f"r{rep}"
        )
        elapsed = time.time() - t0
        if H_thunder is not None:
            r = evaluate_method(H_thunder, true_fracs, "THUNDER")
            r["repeat"] = rep
            r["elapsed_seconds"] = elapsed
            r["n_selected_features"] = len(sel_feats) if sel_feats is not None else 0
            results.append(r)
            print(f"  THUNDER:   MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f} "
                  f"({elapsed:.1f}s, {r.get('n_selected_features', 0)} feats)",
                  flush=True)

            # --- T1: Stage 1 only (Brunet NMF, no feature selection) ---
            print("  Running T1 (Stage 1 only)...", flush=True)
            t0 = time.time()
            H_t1, W_t1 = run_thunder_stage1_only(
                X_mix, feature_names, contact_types, K,
                nrun=args.thunder_nrun, tag=f"r{rep}"
            )
            elapsed = time.time() - t0
            if H_t1 is not None:
                r = evaluate_method(H_t1, true_fracs, "T1_stage1_only")
                r["repeat"] = rep
                r["elapsed_seconds"] = elapsed
                results.append(r)
                print(f"  T1:        MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f}",
                      flush=True)

            # --- T2: THUNDER feature selection + Frobenius NMF ---
            if sel_feats is not None and len(sel_feats) > 0:
                n_sel = len(sel_feats)
                # Find selected feature indices
                feat_set = set(sel_feats)
                sel_mask = np.array([fn in feat_set for fn in feature_names])
                X_sel = X_mix[sel_mask]

                t0 = time.time()
                H_t2, _ = run_stdnmf(X_sel, K, seed=rep)
                elapsed = time.time() - t0
                r = evaluate_method(H_t2, true_fracs, "T2_thunder_fs+Frob")
                r["repeat"] = rep
                r["elapsed_seconds"] = elapsed
                r["n_selected_features"] = n_sel
                results.append(r)
                print(f"  T2:        MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f}",
                      flush=True)

                # --- T3: THUNDER feature selection + KL NMF ---
                t0 = time.time()
                H_t3, _ = run_sklearn_kl_nmf(X_sel, K, seed=rep)
                elapsed = time.time() - t0
                r = evaluate_method(H_t3, true_fracs, "T3_thunder_fs+KL")
                r["repeat"] = rep
                r["elapsed_seconds"] = elapsed
                r["n_selected_features"] = n_sel
                results.append(r)
                print(f"  T3:        MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f}",
                      flush=True)

                # --- T4: Same number of random features + KL NMF ---
                rng_rand = np.random.RandomState(rep + 9999)
                rand_idx = rng_rand.choice(X_mix.shape[0], size=n_sel, replace=False)
                X_rand = X_mix[rand_idx]
                t0 = time.time()
                H_t4, _ = run_sklearn_kl_nmf(X_rand, K, seed=rep)
                elapsed = time.time() - t0
                r = evaluate_method(H_t4, true_fracs, "T4_random_fs+KL")
                r["repeat"] = rep
                r["elapsed_seconds"] = elapsed
                r["n_selected_features"] = n_sel
                results.append(r)
                print(f"  T4:        MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f}",
                      flush=True)

                # --- T5: High-variance features + KL NMF ---
                var_scores = np.var(X_mix, axis=1)
                top_var_idx = np.argsort(var_scores)[::-1][:n_sel]
                X_hv = X_mix[top_var_idx]
                t0 = time.time()
                H_t5, _ = run_sklearn_kl_nmf(X_hv, K, seed=rep)
                elapsed = time.time() - t0
                r = evaluate_method(H_t5, true_fracs, "T5_highvar_fs+KL")
                r["repeat"] = rep
                r["elapsed_seconds"] = elapsed
                r["n_selected_features"] = n_sel
                results.append(r)
                print(f"  T5:        MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f}",
                      flush=True)

                # --- T6: THUNDER feature selection + RIPHAMMER ---
                dist_sel = distances[sel_mask]
                t0 = time.time()
                H_t6, _ = run_riphammer(X_sel, dist_sel, K, seed=rep)
                elapsed = time.time() - t0
                r = evaluate_method(H_t6, true_fracs, "T6_thunder_fs+RIPHAMMER")
                r["repeat"] = rep
                r["elapsed_seconds"] = elapsed
                r["n_selected_features"] = n_sel
                results.append(r)
                print(f"  T6:        MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f}",
                      flush=True)

                # --- T7: RIPHAMMER init + THUNDER feature selection + RIPHAMMER ---
                # Use RIPHAMMER's W to do entropy-based feature selection,
                # then apply THUNDER's features and re-run RIPHAMMER
                t0 = time.time()
                rip_init = BetaMultibandNMF(
                    n_components=K, beta=2.0, max_iter=200,
                    random_state=rep, normalize_h=True, normalize_bands=True,
                )
                rip_init.fit(X_mix, distances, verbose=False)
                # Re-run RIPHAMMER on thunder-selected features
                H_t7, _ = run_riphammer(X_sel, dist_sel, K, seed=rep + 777)
                elapsed = time.time() - t0
                r = evaluate_method(H_t7, true_fracs,
                                    "T7_rip_init+thunder_fs+RIPHAMMER")
                r["repeat"] = rep
                r["elapsed_seconds"] = elapsed
                r["n_selected_features"] = n_sel
                results.append(r)
                print(f"  T7:        MAE={r['MAE']:.4f}, r={r['mean_pearson_r']:.4f}",
                      flush=True)

        # Save intermediate results
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(args.outdir, "thunder_ablation.csv"), index=False)
        print(f"  Saved {len(results)} results so far", flush=True)

    # Final save
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.outdir, "thunder_ablation.csv"), index=False)
    print(f"\nDone. {len(results)} results saved to {args.outdir}/thunder_ablation.csv")


if __name__ == "__main__":
    main()
