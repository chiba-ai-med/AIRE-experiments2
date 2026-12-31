#!/usr/bin/env python3
"""Round 4 Phase 5: Full-genome validation with validation seeds.

Runs top methods from chr19 screening on all 19 autosomes.
Seeds: 5000, 6000, 7000, 8000, 9000 (validation set, disjoint from dev & final).

Usage:
  python -I src/round4_fullgenome_validation.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round4/fullgenome_validation

  # Include THUNDER R (slow, ~1h+ per repeat):
  python -I src/round4_fullgenome_validation.py \
    --sim-dir output/simulation_100000 \
    --outdir results/round4/fullgenome_validation --include-thunder-r --thunder-nrun 5
"""
import argparse
import gc
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF as skNMF

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures,
)
from experimental.beta_nmf import BetaMultibandNMF
from experimental.feature_selection import entropy_specificity, select_features
from experimental.hybrid_nmf import TwoStageNMF
from experimental.thunder_reimpl import (
    run_thunder_python, thunder_feature_score, thunder_select_features,
)
import riphammer

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/round4_fullgenome_tmp"

VALIDATION_SEEDS = [5000, 6000, 7000, 8000, 9000]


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
    pure_types = [
        "CD4_SP_thymocyte", "DN_thymocyte",
        "DP_thymocyte", "Mature_Treg_GFP",
    ]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances, feature_names, contact_types


def evaluate(H_est, true_fracs, method_name, elapsed, seed):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    perm_mae = hungarian_match_mae(H_T, true_fracs)
    mae2 = compute_full_metrics(H_T, true_fracs, perm_mae)["MAE"]
    return {
        "method": method_name, "seed": seed,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "mean_spearman_rho": m["mean_spearman_rho"],
        "MAE_by_mae_perm": mae2, "elapsed_seconds": elapsed,
    }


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
        return None
    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T
    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H


def method_riphammer_original(X_mix, distances, K, seed, MI):
    rip = riphammer.MultibandNMF(
        n_components=K, max_iter=MI, random_state=seed,
        mode="single", normalize_h=True, normalize_bands=True,
    )
    rip.fit(X_mix, distances, verbose=False)
    return rip.H_


def method_std_nmf_frob(X_mix, K, seed, MI):
    model = skNMF(
        n_components=K, init="random", random_state=seed,
        max_iter=MI, solver="mu", beta_loss="frobenius",
    )
    model.fit_transform(np.maximum(X_mix, 0))
    return model.components_


def method_twostage_ent_kl(X_mix, distances, K, seed, MI, fs_frac=0.30):
    ts = TwoStageNMF(
        n_components=K, max_iter=MI, random_state=seed,
        fs_method="entropy", fs_scope="per_band", fs_fraction=fs_frac,
        stage1_beta=2.0, stage2_beta=1.0,
    )
    ts.fit(X_mix, distances)
    return ts.H_


def method_consensus_twostage(X_mix, distances, K, seed, MI, n_runs=5, fs_frac=0.30):
    best_H = None
    best_loss = np.inf
    for run_i in range(n_runs):
        ts = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=seed + run_i * 7,
            fs_method="entropy", fs_scope="per_band", fs_fraction=fs_frac,
            stage1_beta=2.0, stage2_beta=1.0,
        )
        ts.fit(X_mix, distances)
        loss = ts.errors_[-1][1] if ts.errors_ else np.inf
        if loss < best_loss:
            best_loss = loss
            best_H = ts.H_.copy()
        del ts
    gc.collect()
    return best_H


def method_thunder_python(X_mix, K, seed, MI):
    H, _, _, _ = run_thunder_python(X_mix, K, seed=seed, max_iter=MI)
    return H


def method_hybrid_thdFS_ripS2(X_mix, distances, K, seed, MI):
    """E1 pattern: THUNDER Stage1 → THUNDER FS → RIPHAMMER multiband Stage2."""
    X_nn = np.maximum(X_mix, 0)
    nonzero = X_nn.sum(axis=1) > 0
    X_work = X_nn[nonzero]
    model1 = skNMF(
        n_components=K, init="random", random_state=seed,
        max_iter=MI, solver="mu", beta_loss="kullback-leibler",
    )
    W1 = model1.fit_transform(X_work)
    W_full = np.zeros((X_mix.shape[0], K))
    W_full[nonzero] = W1
    is_intra = np.ones(X_mix.shape[0], dtype=bool)
    scores = thunder_feature_score(W_full)
    selected = thunder_select_features(W_full, is_intra, scores)
    if selected.sum() < K * 2:
        return model1.components_
    model2 = BetaMultibandNMF(
        n_components=K, beta=1.0, max_iter=MI,
        random_state=seed + 500, normalize_h=True, normalize_bands=True,
    )
    model2.fit(X_mix[selected], distances[selected])
    return model2.H_.copy()


def method_consensus_hybrid(X_mix, distances, K, seed, MI, n_runs=5):
    """Consensus of E1 pattern (THUNDER FS + multiband S2)."""
    best_H = None
    best_loss = np.inf
    for run_i in range(n_runs):
        s = seed + run_i * 7
        X_nn = np.maximum(X_mix, 0)
        nonzero = X_nn.sum(axis=1) > 0
        X_work = X_nn[nonzero]
        model1 = skNMF(
            n_components=K, init="random", random_state=s,
            max_iter=MI, solver="mu", beta_loss="kullback-leibler",
        )
        W1 = model1.fit_transform(X_work)
        W_full = np.zeros((X_mix.shape[0], K))
        W_full[nonzero] = W1
        is_intra = np.ones(X_mix.shape[0], dtype=bool)
        scores = thunder_feature_score(W_full)
        selected = thunder_select_features(W_full, is_intra, scores)
        if selected.sum() < K * 2:
            continue
        model2 = BetaMultibandNMF(
            n_components=K, beta=1.0, max_iter=MI,
            random_state=s + 500, normalize_h=True, normalize_bands=True,
        )
        model2.fit(X_mix[selected], distances[selected])
        loss = model2.errors_[-1][1] if model2.errors_ else np.inf
        if loss < best_loss:
            best_loss = loss
            best_H = model2.H_.copy()
        del model1, model2
    gc.collect()
    return best_H


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--include-thunder-r", action="store_true")
    parser.add_argument("--thunder-nrun", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=VALIDATION_SEEDS)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading full-genome simulation data...", flush=True)
    X_pure, distances, feature_names, contact_types = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    N = X_pure.shape[0]
    print(f"  {N} features, K={K}, M={args.M}", flush=True)

    MI = args.max_iter
    all_results = []
    outfile = os.path.join(args.outdir, "fullgenome_validation.csv")

    methods = [
        ("StdNMF_Frob", lambda X, d, s: method_std_nmf_frob(X, K, s, MI)),
        ("RIPHAMMER_orig", lambda X, d, s: method_riphammer_original(X, d, K, s, MI)),
        ("FS_ent+KL_5pct", lambda X, d, s: method_twostage_ent_kl(X, d, K, s, MI, 0.05)),
        ("FS_ent+KL_15pct", lambda X, d, s: method_twostage_ent_kl(X, d, K, s, MI, 0.15)),
        ("FS_ent+KL_30pct", lambda X, d, s: method_twostage_ent_kl(X, d, K, s, MI, 0.30)),
        ("ConsFS+KL_5run", lambda X, d, s: method_consensus_twostage(X, d, K, s, MI, 5, 0.30)),
        ("ConsFS+KL_5run_5pct", lambda X, d, s: method_consensus_twostage(X, d, K, s, MI, 5, 0.05)),
        ("Hybrid_thdFS_ripS2", lambda X, d, s: method_hybrid_thdFS_ripS2(X, d, K, s, MI)),
        ("THUNDER_py", lambda X, d, s: method_thunder_python(X, K, s, MI)),
    ]

    for seed_i, seed in enumerate(args.seeds):
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed} ({seed_i+1}/{len(args.seeds)})", flush=True)
        print(f"{'='*60}", flush=True)

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        for mname, mfunc in methods:
            t0 = time.time()
            try:
                H = mfunc(X_mix, distances, seed)
                elapsed = time.time() - t0
                r = evaluate(H, true_fracs, mname, elapsed, seed)
                all_results.append(r)
                print(f"  {mname:35s}: MAE={r['MAE']:.5f} r={r['mean_pearson_r']:.5f} "
                      f"({elapsed:.1f}s)", flush=True)
            except Exception as e:
                elapsed = time.time() - t0
                all_results.append({
                    "method": mname, "seed": seed, "MAE": np.nan,
                    "RMSE": np.nan, "mean_pearson_r": np.nan,
                    "mean_spearman_rho": np.nan, "MAE_by_mae_perm": np.nan,
                    "elapsed_seconds": elapsed,
                })
                print(f"  {mname:35s}: FAILED ({e})", flush=True)
            gc.collect()

        if args.include_thunder_r:
            t0 = time.time()
            H_tr = run_thunder_r(X_mix, feature_names, contact_types,
                                 K, args.thunder_nrun, f"s{seed}")
            elapsed = time.time() - t0
            if H_tr is not None:
                r = evaluate(H_tr, true_fracs,
                             f"THUNDER_R_nrun{args.thunder_nrun}", elapsed, seed)
                all_results.append(r)
                print(f"  {'THUNDER_R_nrun'+str(args.thunder_nrun):35s}: "
                      f"MAE={r['MAE']:.5f} r={r['mean_pearson_r']:.5f} "
                      f"({elapsed:.1f}s)", flush=True)
            else:
                all_results.append({
                    "method": f"THUNDER_R_nrun{args.thunder_nrun}",
                    "seed": seed, "MAE": np.nan, "RMSE": np.nan,
                    "mean_pearson_r": np.nan, "mean_spearman_rho": np.nan,
                    "MAE_by_mae_perm": np.nan, "elapsed_seconds": elapsed,
                })
                print(f"  THUNDER_R_nrun{args.thunder_nrun:35s}: FAILED", flush=True)

        df = pd.DataFrame(all_results)
        df.to_csv(outfile, index=False)
        print(f"  Saved {len(all_results)} results to {outfile}", flush=True)

    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}", flush=True)
    print(f"Final: {len(df)} rows saved to {outfile}", flush=True)
    print(f"{'='*60}", flush=True)
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"), time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print("\nSummary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
