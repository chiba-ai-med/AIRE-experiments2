#!/usr/bin/env python3
"""Round 4: Full-genome validation of best methods from chr19 screening.

Runs top methods from Round 4 screening on all 1.2M features.
Uses validation seeds (5000+) separated from development seeds (0-4000).

Top methods from chr19 screening (5 repeats):
  1. S5_consFS+KL_5run_best  MAE=0.033±0.014
  2. THUNDER_py_fixed        MAE=0.036±0.015
  3. S4_bw5_ent+KL_15pct     MAE=0.055±0.024
  Exchange winner: E1 (THUNDER S1→FS→RIPHAMMER S2) MAE=0.034±0.007

Usage:
  OMP_NUM_THREADS=4 python -I src/round4_fullgenome.py \
    --sim-dir output/simulation_100000 --outdir results/round4/fullgenome --n-repeats 5

  # Include R-based THUNDER:
  OMP_NUM_THREADS=4 python -I src/round4_fullgenome.py \
    --sim-dir output/simulation_100000 --outdir results/round4/fullgenome \
    --n-repeats 5 --include-thunder-r
"""
import argparse
import os
import sys
import time
import subprocess

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF as skNMF

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures
)
from experimental.beta_nmf import BetaMultibandNMF
from experimental.hybrid_nmf import TwoStageNMF
from experimental.thunder_reimpl import run_thunder_python, thunder_feature_score, thunder_select_features
from experimental.consensus_nmf import consensus_multiband_nmf
from experimental.feature_selection import entropy_specificity, select_features

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/round4_fullgenome_tmp"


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
        lambda r: f"{r['chr']}_{r['bin_i']}_{r['bin_j']}", axis=1).values
    contact_types = np.array(["intra"] * len(features))
    pure_types = ["CD4_SP_thymocyte", "DN_thymocyte",
                  "DP_thymocyte", "Mature_Treg_GFP"]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances, feature_names, contact_types


def evaluate(H_est, true_fracs, method_name, elapsed, rep, extra=None):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    perm_mae = hungarian_match_mae(H_T, true_fracs)
    mae2 = compute_full_metrics(H_T, true_fracs, perm_mae)["MAE"]
    result = {
        "method": method_name, "repeat": rep,
        "MAE": m["MAE"], "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "mean_spearman_rho": m["mean_spearman_rho"],
        "MAE_by_mae_perm": mae2, "elapsed_seconds": elapsed,
    }
    if extra:
        result.update(extra)
    return result


def run_thunder_r(X_mix, feature_names, contact_types, K, nrun=1, tag=""):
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
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
    if result.returncode != 0:
        return None
    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T
    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H


def run_consensus_twostage(X, distances, K, n_runs, seed, max_iter=300,
                           fs_method="entropy", fs_fraction=0.30,
                           stage1_beta=2.0, stage2_beta=1.0,
                           strategy="best"):
    all_H = []
    all_loss = []
    for run_i in range(n_runs):
        model = TwoStageNMF(
            n_components=K, max_iter=max_iter,
            random_state=seed + run_i * 7,
            fs_method=fs_method, fs_fraction=fs_fraction,
            fs_scope="per_band",
            stage1_beta=stage1_beta, stage2_beta=stage2_beta,
        )
        model.fit(X, distances)
        H = model.get_H_normalized()
        all_H.append(H)
        loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_loss.append(loss)
    if strategy == "best":
        best_idx = np.argmin(all_loss)
        return all_H[best_idx], {"n_runs": n_runs, "best_loss": float(all_loss[best_idx])}
    elif strategy == "mean":
        H_mean = np.mean(all_H, axis=0)
        cs = H_mean.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return H_mean / cs, {"n_runs": n_runs}
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--include-thunder-r", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading full-genome simulation data...", flush=True)
    X_pure, distances, feature_names, contact_types = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    N = X_pure.shape[0]
    print(f"  {N} features, K={K}, M={args.M}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "fullgenome_validation.csv")
    MI = args.max_iter

    for rep in range(args.n_repeats):
        seed = 5000 + rep * 1000
        print(f"\n{'='*60}")
        print(f"Repeat {rep}/{args.n_repeats} (seed={seed})")
        print(f"{'='*60}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        def ev(H, name, t0, extra=None):
            r = evaluate(H, true_fracs, name, time.time()-t0, rep, extra)
            all_results.append(r)
            print(f"  {name:40s}: MAE={r['MAE']:.5f}, "
                  f"r={r['mean_pearson_r']:.5f} ({r['elapsed_seconds']:.1f}s)",
                  flush=True)
            df = pd.DataFrame(all_results)
            df.to_csv(outfile, index=False)

        # === Baselines ===
        t0 = time.time()
        sk = skNMF(n_components=K, init="random", random_state=seed, max_iter=MI)
        sk.fit_transform(np.maximum(X_mix, 0))
        ev(sk.components_, "StdNMF", t0)

        import riphammer
        t0 = time.time()
        rip = riphammer.MultibandNMF(
            n_components=K, max_iter=MI, random_state=seed,
            mode="single", normalize_h=True, normalize_bands=True,
        )
        rip.fit(X_mix, distances, verbose=False)
        ev(rip.H_, "RIPHAMMER_baseline", t0)

        # === Round 3 best: FS_ent+KL_30% (old: same beta both stages) ===
        t0 = time.time()
        r3 = TwoStageNMF(
            n_components=K, beta=1.0, max_iter=MI, random_state=seed,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
        )
        r3.fit(X_mix, distances)
        ev(r3.H_, "R3_FS_ent+KL_30pct", t0)

        # === Top screening methods ===
        # S4_bw5_ent+KL_15pct (3rd best in screening)
        t0 = time.time()
        ts_bw5 = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=seed,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.15,
            stage1_beta=2.0, stage2_beta=1.0, bandwidth=5,
        )
        ts_bw5.fit(X_mix, distances)
        ev(ts_bw5.H_, "S4_bw5_ent+KL_15pct", t0)

        # Ent+KL_5pct (best single-run non-consensus)
        t0 = time.time()
        ts_5 = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=seed,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.05,
            stage1_beta=2.0, stage2_beta=1.0,
        )
        ts_5.fit(X_mix, distances)
        ev(ts_5.H_, "Ent+KL_5pct", t0)

        # Ent+KL_30pct (Frob→KL, standard)
        t0 = time.time()
        ts_30 = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=seed,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
            stage1_beta=2.0, stage2_beta=1.0,
        )
        ts_30.fit(X_mix, distances)
        ev(ts_30.H_, "Ent+KL_30pct", t0)

        # === §3.5: Consensus TwoStageNMF (best of 5) — chr19 screening winner ===
        t0 = time.time()
        H_c, info = run_consensus_twostage(
            X_mix, distances, K, n_runs=5, seed=seed,
            max_iter=MI, fs_method="entropy", fs_fraction=0.30,
            stage1_beta=2.0, stage2_beta=1.0, strategy="best",
        )
        ev(H_c, "ConsFS+KL_5run_best_30pct", t0, info)

        # Consensus with 5% (alternative)
        t0 = time.time()
        H_c2, info2 = run_consensus_twostage(
            X_mix, distances, K, n_runs=5, seed=seed,
            max_iter=MI, fs_method="entropy", fs_fraction=0.05,
            stage1_beta=2.0, stage2_beta=1.0, strategy="best",
        )
        ev(H_c2, "ConsFS+KL_5run_best_5pct", t0, info2)

        # === Exchange E1: THUNDER S1 → THUNDER FS → RIPHAMMER S2 ===
        t0 = time.time()
        X_nn = np.maximum(X_mix, 0)
        nonzero = X_nn.sum(axis=1) > 0
        sk_s1 = skNMF(n_components=K, init="random", random_state=seed,
                       max_iter=MI, solver="mu", beta_loss="kullback-leibler")
        W_s1 = sk_s1.fit_transform(X_nn[nonzero])
        W_full = np.zeros((N, K))
        W_full[nonzero] = W_s1
        is_intra = np.ones(N, dtype=bool)
        scores_e1 = thunder_feature_score(W_full)
        sel_e1 = thunder_select_features(W_full, is_intra, scores_e1)
        if sel_e1.sum() > K:
            rip_s2 = BetaMultibandNMF(
                n_components=K, beta=1.0, max_iter=MI,
                random_state=seed + 500, normalize_h=True, normalize_bands=True,
            )
            rip_s2.fit(X_mix[sel_e1], distances[sel_e1])
            ev(rip_s2.H_, "E1_thdS1_thdFS_ripS2", t0,
               {"n_selected": int(sel_e1.sum())})

        # === THUNDER Python (fixed) ===
        t0 = time.time()
        H_tp, _, _, info_tp = run_thunder_python(X_mix, K, seed=seed, max_iter=MI)
        ev(H_tp, "THUNDER_py_fixed", t0)

        # === Official THUNDER R ===
        if args.include_thunder_r:
            for nrun in [1, 10]:
                print(f"  Running THUNDER R (nrun={nrun})...", flush=True)
                t0 = time.time()
                H_tr = run_thunder_r(X_mix, feature_names, contact_types, K,
                                      nrun=nrun, tag=f"r{rep}_n{nrun}")
                if H_tr is not None:
                    ev(H_tr, f"THUNDER_R_nrun{nrun}", t0)
                else:
                    print(f"    THUNDER R (nrun={nrun}) FAILED", flush=True)

    # Final summary
    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}")
    print(f"Full-genome validation: {len(df)} results saved to {outfile}")
    print(f"{'='*60}")
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print("\nSummary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
