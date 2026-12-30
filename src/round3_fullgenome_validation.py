#!/usr/bin/env python3
"""Round 3: Full-genome validation of promising methods from chr19 screening.

Top methods to validate:
  1. FS_ent+KL_30% (entropy FS + KL NMF, 30% features)
  2. FS_ent+KL_15%
  3. T0: THUNDER Python reimplementation
  4. T3: THUNDER FS + KL (Python reimpl of THUNDER feature selection)
  5. KL multiband (KL + band norm, from earlier full-genome results)
  6. RIPHAMMER baseline
  7. StdNMF baseline

Also includes official THUNDER (R) comparison on a subset.

Usage:
  python -I src/round3_fullgenome_validation.py --sim-dir output/simulation_100000 \
    --outdir results/round3 --n-repeats 5

  # Include R-based THUNDER:
  python -I src/round3_fullgenome_validation.py --sim-dir output/simulation_100000 \
    --outdir results/round3 --n-repeats 3 --include-thunder-r
"""
import argparse
import os
import sys
import time
import subprocess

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
from experimental.thunder_reimpl import run_thunder_python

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
    contact_types = np.array(["intra"] * len(features))
    pure_types = ["CD4_SP_thymocyte", "DN_thymocyte",
                  "DP_thymocyte", "Mature_Treg_GFP"]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    X_pure = X_bulk[:, pure_idx]
    return X_pure, distances, feature_names, contact_types


def evaluate(H_est, true_fracs, method_name, elapsed, rep, extra=None):
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T
    perm, _ = hungarian_match_corr(H_T, true_fracs)
    m = compute_full_metrics(H_T, true_fracs, perm)
    perm_mae = hungarian_match_mae(H_T, true_fracs)
    mae2 = compute_full_metrics(H_T, true_fracs, perm_mae)["MAE"]
    result = {
        "method": method_name,
        "repeat": rep,
        "MAE": m["MAE"],
        "RMSE": m["RMSE"],
        "mean_pearson_r": m["mean_pearson_r"],
        "mean_spearman_rho": m["mean_spearman_rho"],
        "MAE_by_mae_perm": mae2,
        "elapsed_seconds": elapsed,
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
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)

    if result.returncode != 0:
        return None

    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T

    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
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

    for rep in range(args.n_repeats):
        # Use validation seeds (5000+)
        seed = 5000 + rep * 1000
        print(f"\n{'='*60}")
        print(f"Repeat {rep}/{args.n_repeats} (seed={seed})")
        print(f"{'='*60}", flush=True)
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        def ev(H, name, t0, extra=None):
            r = evaluate(H, true_fracs, name, time.time()-t0, rep, extra)
            all_results.append(r)
            print(f"  {name:28s}: MAE={r['MAE']:.4f}, "
                  f"r={r['mean_pearson_r']:.4f} ({r['elapsed_seconds']:.1f}s)",
                  flush=True)
            df = pd.DataFrame(all_results)
            df.to_csv(outfile, index=False)
            return r

        # === StdNMF ===
        t0 = time.time()
        sk = skNMF(n_components=K, init="random", random_state=seed, max_iter=500)
        sk.fit_transform(np.maximum(X_mix, 0))
        ev(sk.components_, "StdNMF", t0)

        # === RIPHAMMER baseline ===
        import riphammer
        t0 = time.time()
        rip = riphammer.MultibandNMF(
            n_components=K, max_iter=500, random_state=seed,
            mode="single", normalize_h=True, normalize_bands=True,
        )
        rip.fit(X_mix, distances, verbose=False)
        ev(rip.H_, "RIPHAMMER", t0)

        # === KL multiband (from earlier promising result) ===
        t0 = time.time()
        kl_mb = BetaMultibandNMF(
            n_components=K, beta=1.0, max_iter=200,
            random_state=seed, normalize_h=True, normalize_bands=True,
        )
        kl_mb.fit(X_mix, distances, verbose=False)
        ev(kl_mb.H_, "KL_multiband", t0)

        # === FS_entropy+KL 15% ===
        t0 = time.time()
        fs15 = TwoStageNMF(
            n_components=K, beta=1.0, max_iter=300,
            random_state=seed, fs_method="entropy",
            fs_scope="per_band", fs_fraction=0.15,
        )
        fs15.fit(X_mix, distances, verbose=False)
        ev(fs15.H_, "FS_ent+KL_15pct", t0,
           {"n_selected": int(fs15.selected_features_.sum())})

        # === FS_entropy+KL 30% ===
        t0 = time.time()
        fs30 = TwoStageNMF(
            n_components=K, beta=1.0, max_iter=300,
            random_state=seed, fs_method="entropy",
            fs_scope="per_band", fs_fraction=0.30,
        )
        fs30.fit(X_mix, distances, verbose=False)
        ev(fs30.H_, "FS_ent+KL_30pct", t0,
           {"n_selected": int(fs30.selected_features_.sum())})

        # === THUNDER Python reimplementation ===
        t0 = time.time()
        H_tp, _, _, info_tp = run_thunder_python(
            X_mix, K, seed=seed, max_iter=300
        )
        ev(H_tp, "THUNDER_py", t0,
           {"n_selected": info_tp.get("n_selected", 0)})

        # === Official THUNDER (R) ===
        if args.include_thunder_r:
            print("  Running official THUNDER (R)...", flush=True)
            t0 = time.time()
            H_tr = run_thunder_r(
                X_mix, feature_names, contact_types, K, nrun=1,
                tag=f"v{rep}"
            )
            if H_tr is not None:
                ev(H_tr, "THUNDER_R", t0)
            else:
                print("  THUNDER (R) failed", flush=True)

    # Final summary
    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}")
    print("FULL-GENOME VALIDATION SUMMARY")
    print(f"{'='*60}")
    summary = df.groupby("method").agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        r_mean=("mean_pearson_r", "mean"),
        time_mean=("elapsed_seconds", "mean"),
    ).sort_values("MAE_mean")
    print(summary.to_string())
    print(f"\nResults saved to {outfile}")


if __name__ == "__main__":
    main()
