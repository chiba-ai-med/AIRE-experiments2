#!/usr/bin/env python3
"""Round 4: Screening on chr19 subset.

Five improvement categories beyond Round 3:
  §3.1: Zero/low-count feature filtering
  §3.2: Gini FS + KL
  §3.3: Feature fraction detailed search (1%-100%)
  §3.4: Band width + fraction joint optimization
  §3.5: Consensus NMF

Also tests Phase 2 bug fixes:
  - TwoStageNMF with separate stage1_beta/stage2_beta
  - Warm start
  - Fixed zero-row handling in entropy_specificity

Usage:
  python -I src/round4_screening.py --sim-dir output/simulation_100000 \
    --outdir results/round4 --n-repeats 5

  # Include R-based THUNDER comparison:
  python -I src/round4_screening.py --sim-dir output/simulation_100000 \
    --outdir results/round4 --n-repeats 5 --include-thunder-r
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
    entropy_specificity, gini_coefficient,
    select_features, thunder_style_selection,
)
from experimental.hybrid_nmf import TwoStageNMF, HybridNMF
from experimental.thunder_reimpl import run_thunder_python

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/claude-1002/s/451074973018/scratchpad/round4_tmp"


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


def filter_low_count(X, distances, min_total=0.0, min_nonzero_frac=0.0):
    """Filter features with low total counts or too many zeros."""
    row_sums = X.sum(axis=1)
    nonzero_fracs = (X > 0).mean(axis=1)
    keep = (row_sums > min_total) & (nonzero_fracs >= min_nonzero_frac)
    return keep


def run_consensus_nmf(X, distances, K, n_runs, beta, max_iter, seed,
                      normalize_bands=True, normalize_h=True,
                      strategy="best"):
    """Run multiple NMF instances and aggregate.

    strategy: 'best' (lowest loss), 'mean', 'median'
    """
    all_H = []
    all_loss = []

    for run_i in range(n_runs):
        model = BetaMultibandNMF(
            n_components=K, beta=beta, max_iter=max_iter,
            random_state=seed + run_i * 7, normalize_h=normalize_h,
            normalize_bands=normalize_bands,
        )
        model.fit(X, distances)
        H = model.get_H_normalized()
        final_loss = model.errors_[-1][1] if model.errors_ else np.inf
        all_H.append(H)
        all_loss.append(final_loss)

    if strategy == "best":
        best_idx = np.argmin(all_loss)
        return all_H[best_idx], {"n_runs": n_runs, "best_loss": all_loss[best_idx]}
    elif strategy == "mean":
        H_mean = np.mean(all_H, axis=0)
        cs = H_mean.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return H_mean / cs, {"n_runs": n_runs}
    elif strategy == "median":
        H_median = np.median(all_H, axis=0)
        cs = H_median.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return H_median / cs, {"n_runs": n_runs}
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def run_consensus_twostage(X, distances, K, n_runs, seed, max_iter=300,
                           fs_method="entropy", fs_fraction=0.30,
                           stage1_beta=2.0, stage2_beta=1.0,
                           strategy="best"):
    """Consensus NMF on TwoStageNMF."""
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
    elif strategy == "median":
        H_median = np.median(all_H, axis=0)
        cs = H_median.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return H_median / cs, {"n_runs": n_runs}
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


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
    parser.add_argument("--thunder-nrun", type=int, default=1)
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
    outfile = os.path.join(args.outdir, f"screening_{chrom_str}.csv")
    MI = args.max_iter

    for rep in range(args.n_repeats):
        print(f"\n{'='*60}")
        print(f"Repeat {rep}/{args.n_repeats}")
        print(f"{'='*60}", flush=True)
        rng = np.random.RandomState(rep * 1000 + 42)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        def ev(H, name, t0, extra=None):
            r = evaluate(H, true_fracs, name, time.time()-t0, rep, extra)
            all_results.append(r)
            mae_s = f"{r['MAE']:.4f}" if not np.isnan(r['MAE']) else "NaN"
            print(f"  {name:40s}: MAE={mae_s} r={r['mean_pearson_r']:.4f} ({r['elapsed_seconds']:.1f}s)",
                  flush=True)
            return r

        # =========================================================
        # BASELINES (from Round 3 for comparison)
        # =========================================================
        import riphammer

        # B0: StdNMF (Frobenius, no bands)
        t0 = time.time()
        sk = skNMF(n_components=K, init="random", random_state=rep, max_iter=MI)
        sk.fit_transform(np.maximum(X_mix, 0))
        ev(sk.components_, "B0_StdNMF_Frob", t0)

        # B1: RIPHAMMER baseline (Frobenius + bands)
        t0 = time.time()
        rip = riphammer.MultibandNMF(
            n_components=K, max_iter=MI, random_state=rep,
            mode="single", normalize_h=True, normalize_bands=True,
        )
        rip.fit(X_mix, distances, verbose=False)
        ev(rip.H_, "B1_RIPHAMMER", t0)

        # B2: Round 3 best = FS_ent+KL_30% (using old TwoStageNMF with same beta)
        t0 = time.time()
        old_ts = TwoStageNMF(
            n_components=K, beta=1.0, max_iter=MI,
            random_state=rep, fs_method="entropy",
            fs_scope="per_band", fs_fraction=0.30,
        )
        old_ts.fit(X_mix, distances)
        ev(old_ts.H_, "B2_R3best_FS_ent_KL30", t0,
           {"n_selected": int(old_ts.selected_features_.sum()) if hasattr(old_ts, 'selected_features_') and old_ts.selected_features_ is not None else -1})

        # =========================================================
        # §3.1: Zero/low-count feature filtering
        # =========================================================
        for min_nz in [0.0, 0.1, 0.3, 0.5]:
            keep = filter_low_count(X_mix, distances, min_nonzero_frac=min_nz)
            n_keep = keep.sum()
            if n_keep < K * 2:
                continue
            X_filt = X_mix[keep]
            d_filt = distances[keep]

            name = f"S1_zeroFilt_nz{int(min_nz*100)}pct"
            t0 = time.time()
            ts = TwoStageNMF(
                n_components=K, max_iter=MI, random_state=rep,
                fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
                stage1_beta=2.0, stage2_beta=1.0,
            )
            ts.fit(X_filt, d_filt)
            ev(ts.H_, name, t0, {"n_kept": int(n_keep), "n_total": N})

        for min_total in [0.0, 0.01, 0.1, 1.0]:
            keep = X_mix.sum(axis=1) > min_total
            n_keep = keep.sum()
            if n_keep < K * 2:
                continue
            X_filt = X_mix[keep]
            d_filt = distances[keep]

            name = f"S1_sumFilt_gt{min_total}"
            t0 = time.time()
            ts = TwoStageNMF(
                n_components=K, max_iter=MI, random_state=rep,
                fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
                stage1_beta=2.0, stage2_beta=1.0,
            )
            ts.fit(X_filt, d_filt)
            ev(ts.H_, name, t0, {"n_kept": int(n_keep), "n_total": N})

        # =========================================================
        # §3.2: Gini FS + KL
        # =========================================================
        for fs_f in [0.05, 0.15, 0.30]:
            name = f"S2_gini+KL_{int(fs_f*100)}pct"
            t0 = time.time()
            ts = TwoStageNMF(
                n_components=K, max_iter=MI, random_state=rep,
                fs_method="gini", fs_scope="per_band", fs_fraction=fs_f,
                stage1_beta=2.0, stage2_beta=1.0,
            )
            ts.fit(X_mix, distances)
            ev(ts.H_, name, t0,
               {"n_selected": int(ts.selected_features_.sum()) if hasattr(ts, 'selected_features_') and ts.selected_features_ is not None else -1})

        # Gini + Frobenius
        for fs_f in [0.15, 0.30]:
            name = f"S2_gini+Frob_{int(fs_f*100)}pct"
            t0 = time.time()
            ts = TwoStageNMF(
                n_components=K, max_iter=MI, random_state=rep,
                fs_method="gini", fs_scope="per_band", fs_fraction=fs_f,
                stage1_beta=2.0, stage2_beta=2.0,
            )
            ts.fit(X_mix, distances)
            ev(ts.H_, name, t0)

        # =========================================================
        # §3.3: Feature fraction detailed search (1%-100%)
        # =========================================================
        for fs_f_pct in [1, 3, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
            fs_f = fs_f_pct / 100.0
            name = f"S3_ent+KL_{fs_f_pct}pct"
            t0 = time.time()
            ts = TwoStageNMF(
                n_components=K, max_iter=MI, random_state=rep,
                fs_method="entropy", fs_scope="per_band", fs_fraction=fs_f,
                stage1_beta=2.0, stage2_beta=1.0,
            )
            ts.fit(X_mix, distances)
            ev(ts.H_, name, t0,
               {"n_selected": int(ts.selected_features_.sum()) if hasattr(ts, 'selected_features_') and ts.selected_features_ is not None else -1})

        # =========================================================
        # §3.4: Band width + fraction joint optimization
        # =========================================================
        max_dist = int(distances.max())
        for max_d in [5, 10, 20, max_dist]:
            d_keep = distances <= max_d
            n_keep_d = d_keep.sum()
            if n_keep_d < K * 2:
                continue
            X_band = X_mix[d_keep]
            d_band = distances[d_keep]

            for fs_f_pct in [15, 30, 50]:
                fs_f = fs_f_pct / 100.0
                name = f"S4_maxD{max_d}_ent+KL_{fs_f_pct}pct"
                t0 = time.time()
                ts = TwoStageNMF(
                    n_components=K, max_iter=MI, random_state=rep,
                    fs_method="entropy", fs_scope="per_band",
                    fs_fraction=fs_f,
                    stage1_beta=2.0, stage2_beta=1.0,
                )
                ts.fit(X_band, d_band)
                ev(ts.H_, name, t0,
                   {"n_features_in": int(n_keep_d), "max_dist": max_d})

        # §3.4b: Bandwidth (merge adjacent distance bands)
        for bw in [2, 3, 5, 10]:
            name = f"S4_bandwidth{bw}_Frob"
            t0 = time.time()
            model = BetaMultibandNMF(
                n_components=K, beta=2.0, max_iter=MI,
                random_state=rep, normalize_h=True, normalize_bands=True,
                bandwidth=bw,
            )
            model.fit(X_mix, distances)
            ev(model.H_, name, t0, {"bandwidth": bw,
               "n_bands": len(model.band_indices_)})

        # §3.4c: Bandwidth + FS+KL joint
        for bw in [2, 5]:
            for fs_f_pct in [15, 30]:
                fs_f = fs_f_pct / 100.0
                name = f"S4_bw{bw}_ent+KL_{fs_f_pct}pct"
                t0 = time.time()
                ts = TwoStageNMF(
                    n_components=K, max_iter=MI, random_state=rep,
                    fs_method="entropy", fs_scope="per_band",
                    fs_fraction=fs_f,
                    stage1_beta=2.0, stage2_beta=1.0,
                    bandwidth=bw,
                )
                ts.fit(X_mix, distances)
                ev(ts.H_, name, t0, {"bandwidth": bw})

        # =========================================================
        # §3.5: Consensus NMF
        # =========================================================
        import gc
        for n_runs in [5]:
            for strat in ["best"]:
                name = f"S5_consensus_{n_runs}run_{strat}"
                t0 = time.time()
                H_c, info = run_consensus_nmf(
                    X_mix, distances, K, n_runs=n_runs, beta=2.0,
                    max_iter=MI, seed=rep * 1000,
                    strategy=strat,
                )
                ev(H_c, name, t0, info)
                del H_c; gc.collect()

        # Consensus on FS+KL
        for n_runs in [5]:
            for strat in ["best"]:
                name = f"S5_consFS+KL_{n_runs}run_{strat}"
                t0 = time.time()
                H_c, info = run_consensus_twostage(
                    X_mix, distances, K, n_runs=n_runs, seed=rep * 1000,
                    max_iter=MI, fs_method="entropy", fs_fraction=0.30,
                    stage1_beta=2.0, stage2_beta=1.0,
                    strategy=strat,
                )
                ev(H_c, name, t0, info)
                del H_c; gc.collect()

        # =========================================================
        # Phase 2 bug fixes validation
        # =========================================================
        # P2a: TwoStageNMF with separate betas (Frob stage1 + KL stage2)
        name = "P2a_FrobS1+KLS2_30pct"
        t0 = time.time()
        ts = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=rep,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
            stage1_beta=2.0, stage2_beta=1.0,
        )
        ts.fit(X_mix, distances)
        ev(ts.H_, name, t0)

        # P2b: TwoStageNMF KL+KL (same as old but explicit)
        name = "P2b_KLS1+KLS2_30pct"
        t0 = time.time()
        ts = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=rep,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
            stage1_beta=1.0, stage2_beta=1.0,
        )
        ts.fit(X_mix, distances)
        ev(ts.H_, name, t0)

        # P2c: Warm start
        name = "P2c_warm_FrobS1+KLS2_30pct"
        t0 = time.time()
        ts = TwoStageNMF(
            n_components=K, max_iter=MI, random_state=rep,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
            stage1_beta=2.0, stage2_beta=1.0,
            stage2_init="warm",
        )
        ts.fit(X_mix, distances)
        ev(ts.H_, name, t0)

        # =========================================================
        # THUNDER Python (fixed reimpl)
        # =========================================================
        t0 = time.time()
        H_tp, _, sel_tp, info_tp = run_thunder_python(
            X_mix, K, seed=rep, max_iter=MI
        )
        ev(H_tp, "THUNDER_py_fixed", t0,
           {"n_selected": info_tp.get("n_selected", 0)})

        # =========================================================
        # Official THUNDER (R)
        # =========================================================
        if args.include_thunder_r:
            for nrun in [1, args.thunder_nrun] if args.thunder_nrun != 1 else [1]:
                print(f"  Running THUNDER R (nrun={nrun})...", flush=True)
                t0 = time.time()
                H_tr, _, _ = run_thunder_r(
                    X_mix, feature_names, contact_types, K, nrun=nrun,
                    tag=f"r{rep}_n{nrun}"
                )
                if H_tr is not None:
                    ev(H_tr, f"THUNDER_R_nrun{nrun}", t0)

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
    print("\nSummary (sorted by MAE):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
