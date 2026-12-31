#!/usr/bin/env python3
"""Round 4 Phase 4: THUNDER exchange experiments.

Swaps components between THUNDER and RIPHAMMER to isolate what matters:
  E1: THUNDER Stage1 → THUNDER FS → RIPHAMMER Stage2
  E2: RIPHAMMER Stage1 → THUNDER FS → THUNDER Stage2
  E3: THUNDER Stage1 → RIPHAMMER FS → THUNDER Stage2
  E4: RIPHAMMER Stage1 → RIPHAMMER FS → RIPHAMMER Stage2
  E5: THUNDER FS on RIPHAMMER W → THUNDER Stage2
  E6: RIPHAMMER FS on THUNDER W → RIPHAMMER Stage2

Usage:
  python -I src/round4_thunder_exchange.py --sim-dir output/simulation_100000 \
    --outdir results/round4/thunder_exchange --n-repeats 5

  # Include full THUNDER R (slow):
  python -I src/round4_thunder_exchange.py --sim-dir output/simulation_100000 \
    --outdir results/round4/thunder_exchange --n-repeats 5 --include-thunder-r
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
from experimental.feature_selection import (
    entropy_specificity, select_features, thunder_style_selection,
)
from experimental.thunder_reimpl import (
    thunder_feature_score, thunder_select_features, run_thunder_python,
)
import riphammer

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/round4_exchange_tmp"


def load_simulation_chr(sim_dir, chromosomes=None):
    X_bulk = np.load(os.path.join(sim_dir, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(sim_dir, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"]
    )
    cells = pd.read_csv(
        os.path.join(sim_dir, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"]
    )
    if chromosomes is not None:
        mask = features["chr"].isin(chromosomes)
        X_bulk = X_bulk[mask]
        features = features[mask].reset_index(drop=True)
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


def riphammer_stage1(X, distances, K, seed, max_iter):
    """RIPHAMMER: multiband Frobenius NMF (Stage 1)."""
    model = BetaMultibandNMF(
        n_components=K, beta=2.0, max_iter=max_iter,
        random_state=seed, normalize_h=True, normalize_bands=True,
    )
    model.fit(X, distances)
    return model.get_W_full(), model.H_.copy()


def thunder_stage1(X, K, seed, max_iter):
    """THUNDER: KL NMF on flat matrix (Stage 1)."""
    X_nn = np.maximum(X, 0)
    nonzero = X_nn.sum(axis=1) > 0
    X_work = X_nn[nonzero]
    model = skNMF(
        n_components=K, init="random", random_state=seed,
        max_iter=max_iter, solver="mu", beta_loss="kullback-leibler",
    )
    W = model.fit_transform(X_work)
    H = model.components_
    W_full = np.zeros((X.shape[0], K))
    W_full[nonzero] = W
    return W_full, H, nonzero


def thunder_fs(W, is_intra=None):
    """THUNDER feature selection: Kim & Park entropy + MAD/SD threshold."""
    if is_intra is None:
        is_intra = np.ones(W.shape[0], dtype=bool)
    scores = thunder_feature_score(W)
    selected = thunder_select_features(W, is_intra, scores)
    return selected, scores


def riphammer_fs(W, H, distances, fraction=0.30):
    """RIPHAMMER feature selection: entropy specificity + per-band top fraction."""
    scores = entropy_specificity(W, H)
    selected = select_features(scores, distances, top_fraction=fraction,
                               scope="per_band")
    return selected, scores


def stage2_thunder(X_sel, K, seed, max_iter):
    """THUNDER Stage 2: KL NMF on selected features."""
    X_nn = np.maximum(X_sel, 0)
    model = skNMF(
        n_components=K, init="random", random_state=seed + 500,
        max_iter=max_iter, solver="mu", beta_loss="kullback-leibler",
    )
    model.fit_transform(X_nn)
    return model.components_


def stage2_riphammer(X_sel, distances_sel, K, seed, max_iter, beta=1.0):
    """RIPHAMMER Stage 2: multiband NMF on selected features."""
    model = BetaMultibandNMF(
        n_components=K, beta=beta, max_iter=max_iter,
        random_state=seed + 500, normalize_h=True, normalize_bands=True,
    )
    model.fit(X_sel, distances_sel)
    return model.H_.copy()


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
        return None, None, None
    H_df = pd.read_csv(output_H, sep="\t", index_col=0)
    H = H_df.values.T
    W_df = pd.read_csv(output_W, sep="\t")
    W = W_df.iloc[:, 1:].values
    sel = W_df.iloc[:, 0].values
    for f in [input_path, output_H, output_W]:
        if os.path.exists(f):
            os.remove(f)
    return H, W, sel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--chromosomes", nargs="+", default=["chr19"])
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--include-thunder-r", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    chrom_str = "+".join(args.chromosomes)
    print(f"Loading simulation data ({chrom_str})...", flush=True)
    X_pure, distances, feature_names, contact_types = \
        load_simulation_chr(args.sim_dir, args.chromosomes)
    K = X_pure.shape[1]
    N = X_pure.shape[0]
    print(f"  {N} features, K={K}, M={args.M}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, f"exchange_{chrom_str}.csv")
    MI = args.max_iter

    for rep in range(args.n_repeats):
        print(f"\n{'='*60}")
        print(f"Repeat {rep}/{args.n_repeats}")
        print(f"{'='*60}", flush=True)
        seed = rep * 1000
        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        def ev(H, name, t0, extra=None):
            r = evaluate(H, true_fracs, name, time.time()-t0, rep, extra)
            all_results.append(r)
            mae_s = f"{r['MAE']:.4f}" if not np.isnan(r['MAE']) else "NaN"
            print(f"  {name:45s}: MAE={mae_s} r={r['mean_pearson_r']:.4f} "
                  f"({r['elapsed_seconds']:.1f}s)", flush=True)

        is_intra = np.ones(N, dtype=bool)

        # === Baselines ===
        # RIPHAMMER full pipeline
        t0 = time.time()
        rip = riphammer.MultibandNMF(
            n_components=K, max_iter=MI, random_state=seed,
            mode="single", normalize_h=True, normalize_bands=True,
        )
        rip.fit(X_mix, distances, verbose=False)
        ev(rip.H_, "BASE_RIPHAMMER", t0)

        # THUNDER Python full pipeline
        t0 = time.time()
        H_tp, _, sel_tp, _ = run_thunder_python(X_mix, K, seed=seed, max_iter=MI)
        ev(H_tp, "BASE_THUNDER_py", t0)

        # THUNDER R (if requested)
        if args.include_thunder_r:
            t0 = time.time()
            H_tr, _, _ = run_thunder_r(X_mix, feature_names, contact_types, K,
                                        nrun=10, tag=f"r{rep}")
            if H_tr is not None:
                ev(H_tr, "BASE_THUNDER_R_n10", t0)

        # === Component extraction ===
        t0_all = time.time()

        # Stage 1 from each
        W_rip, H_rip = riphammer_stage1(X_mix, distances, K, seed, MI)
        W_thd, H_thd, nonzero_thd = thunder_stage1(X_mix, K, seed, MI)

        # Feature selection from each
        sel_thd_on_thd, _ = thunder_fs(W_thd, is_intra)
        sel_thd_on_rip, _ = thunder_fs(W_rip, is_intra)
        sel_rip_on_rip, _ = riphammer_fs(W_rip, H_rip, distances, 0.30)
        sel_rip_on_thd, _ = riphammer_fs(W_thd, H_thd, distances, 0.30)

        n_thd = sel_thd_on_thd.sum()
        n_rip = sel_rip_on_rip.sum()
        print(f"  [Info] THUNDER FS selected {n_thd}, "
              f"RIPHAMMER FS selected {n_rip}", flush=True)

        # === Exchange experiments ===

        # E1: THUNDER S1 → THUNDER FS → RIPHAMMER S2
        if n_thd > K:
            t0 = time.time()
            H_e1 = stage2_riphammer(X_mix[sel_thd_on_thd],
                                     distances[sel_thd_on_thd], K, seed, MI)
            ev(H_e1, "E1_thdS1_thdFS_ripS2", t0,
               {"n_selected": int(n_thd)})

        # E2: RIPHAMMER S1 → THUNDER FS → THUNDER S2
        if sel_thd_on_rip.sum() > K:
            t0 = time.time()
            H_e2 = stage2_thunder(X_mix[sel_thd_on_rip], K, seed, MI)
            ev(H_e2, "E2_ripS1_thdFS_thdS2", t0,
               {"n_selected": int(sel_thd_on_rip.sum())})

        # E3: THUNDER S1 → RIPHAMMER FS → THUNDER S2
        if sel_rip_on_thd.sum() > K:
            t0 = time.time()
            H_e3 = stage2_thunder(X_mix[sel_rip_on_thd], K, seed, MI)
            ev(H_e3, "E3_thdS1_ripFS_thdS2", t0,
               {"n_selected": int(sel_rip_on_thd.sum())})

        # E4: RIPHAMMER S1 → RIPHAMMER FS → RIPHAMMER S2
        if n_rip > K:
            t0 = time.time()
            H_e4 = stage2_riphammer(X_mix[sel_rip_on_rip],
                                     distances[sel_rip_on_rip], K, seed, MI)
            ev(H_e4, "E4_ripS1_ripFS_ripS2", t0,
               {"n_selected": int(n_rip)})

        # E5: THUNDER FS on RIPHAMMER W → RIPHAMMER S2
        if sel_thd_on_rip.sum() > K:
            t0 = time.time()
            H_e5 = stage2_riphammer(X_mix[sel_thd_on_rip],
                                     distances[sel_thd_on_rip], K, seed, MI)
            ev(H_e5, "E5_thdFS_on_ripW_ripS2", t0)

        # E6: RIPHAMMER FS on THUNDER W → RIPHAMMER S2
        if sel_rip_on_thd.sum() > K:
            t0 = time.time()
            H_e6 = stage2_riphammer(X_mix[sel_rip_on_thd],
                                     distances[sel_rip_on_thd], K, seed, MI)
            ev(H_e6, "E6_ripFS_on_thdW_ripS2", t0)

        # E7: Best RIPHAMMER config (ent+KL 30%, Frob→KL, warm)
        from experimental.hybrid_nmf import TwoStageNMF
        t0 = time.time()
        ts = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=seed,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
            stage1_beta=2.0, stage2_beta=1.0, stage2_init="warm",
        )
        ts.fit(X_mix, distances)
        ev(ts.H_, "E7_RIPHAMMER_best_config", t0)

        # E8: Consensus FS+KL (5 runs, best) — screening top method
        from experimental.hybrid_nmf import TwoStageNMF as _TS
        t0 = time.time()
        cons_all_H, cons_all_loss = [], []
        for ci in range(5):
            cm = _TS(
                n_components=K, max_iter=MI,
                random_state=seed + ci * 7,
                fs_method="entropy", fs_fraction=0.30,
                fs_scope="per_band",
                stage1_beta=2.0, stage2_beta=1.0,
            )
            cm.fit(X_mix, distances)
            cons_all_H.append(cm.get_H_normalized())
            cons_all_loss.append(
                cm.errors_[-1][1] if cm.errors_ else np.inf)
        best_ci = np.argmin(cons_all_loss)
        ev(cons_all_H[best_ci], "E8_consFS+KL_5run_best", t0)

        # Save after each repeat
        df = pd.DataFrame(all_results)
        df.to_csv(outfile, index=False)
        print(f"  Saved {len(all_results)} results to {outfile}", flush=True)

    # Final summary
    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}")
    print(f"Final: {len(df)} rows saved to {outfile}")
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
