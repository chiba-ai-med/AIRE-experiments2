#!/usr/bin/env python3
"""Round 3: Fast screening on chr19 subset (30K features).

Tests all improvement categories efficiently:
  1. β-divergence (Frobenius, KL, β=1.5)
  2. Feature selection (entropy × 5/15/30%)
  3. Anchor estimation
  4. Shared-specific separation
  5. Adaptive band weights
  6. THUNDER Python reimplementation
  7. Key hybrid combinations

Usage:
  python -I src/round3_fast_screening.py --sim-dir output/simulation_100000 \
    --outdir results/round3 --n-repeats 5

  # Include R-based THUNDER comparison:
  python -I src/round3_fast_screening.py --sim-dir output/simulation_100000 \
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
from experimental.feature_selection import (
    entropy_specificity, top_two_margin, gini_coefficient,
    select_features,
)
from experimental.anchor_nmf import (
    robust_spa, distance_aware_anchors, estimate_H_from_anchors,
)
from experimental.shared_specific_nmf import SharedSpecificNMF
from experimental.weighted_band_nmf import WeightedMultibandNMF
from experimental.hybrid_nmf import TwoStageNMF, HybridNMF
from experimental.thunder_reimpl import run_thunder_python, run_thunder_stage1_only

RSCRIPT = "/home/koki/anaconda3/envs/r-4.5/bin/Rscript"
THUNDER_SCRIPT = os.path.join(os.path.dirname(__file__), "run_thunder_generic.R")
TMPDIR = "/tmp/claude-1002/s/451074973018/scratchpad/round3_tmp"


def load_simulation_chr(sim_dir, chromosomes=None):
    """Load simulation data, optionally subset to specific chromosomes."""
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
    """Run official THUNDER via R."""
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
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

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
            print(f"  {name:28s}: MAE={mae_s} ({r['elapsed_seconds']:.1f}s)",
                  flush=True)
            return r

        # === Baselines ===
        # StdNMF (Frobenius, no bands)
        t0 = time.time()
        sk = skNMF(n_components=K, init="random", random_state=rep, max_iter=MI)
        sk.fit_transform(np.maximum(X_mix, 0))
        ev(sk.components_, "R0_StdNMF", t0)

        # RIPHAMMER baseline (Frobenius + bands)
        import riphammer
        t0 = time.time()
        rip = riphammer.MultibandNMF(
            n_components=K, max_iter=MI, random_state=rep,
            mode="single", normalize_h=True, normalize_bands=True,
        )
        rip.fit(X_mix, distances, verbose=False)
        ev(rip.H_, "RB_RIPHAMMER", t0)

        # === §1: THUNDER variants ===
        # THUNDER Python (full pipeline)
        t0 = time.time()
        H_tp, _, sel_tp, info_tp = run_thunder_python(
            X_mix, K, seed=rep, max_iter=MI
        )
        ev(H_tp, "T0_THUNDER_py", t0,
           {"n_selected": info_tp.get("n_selected", 0)})

        # T1: Stage 1 only (KL NMF, no feature selection)
        t0 = time.time()
        H_t1, _ = run_thunder_stage1_only(X_mix, K, seed=rep, max_iter=MI)
        ev(H_t1, "T1_KL_no_fs", t0)

        # T2: THUNDER FS + Frobenius
        if sel_tp is not None and sel_tp.sum() > K:
            X_sel = X_mix[sel_tp]
            t0 = time.time()
            sk2 = skNMF(n_components=K, init="random", random_state=rep, max_iter=MI)
            sk2.fit_transform(np.maximum(X_sel, 0))
            ev(sk2.components_, "T2_thunderFS+Frob", t0,
               {"n_selected": int(sel_tp.sum())})

            # T3: THUNDER FS + KL
            t0 = time.time()
            sk3 = skNMF(n_components=K, init="random", random_state=rep,
                        max_iter=MI, solver="mu", beta_loss="kullback-leibler")
            sk3.fit_transform(np.maximum(X_sel, 0))
            ev(sk3.components_, "T3_thunderFS+KL", t0)

            # T4: Random FS (same count) + KL
            rng_rand = np.random.RandomState(rep + 9999)
            rand_sel = np.zeros(N, dtype=bool)
            rand_idx = rng_rand.choice(N, size=int(sel_tp.sum()), replace=False)
            rand_sel[rand_idx] = True
            X_rand = X_mix[rand_sel]
            t0 = time.time()
            sk4 = skNMF(n_components=K, init="random", random_state=rep,
                        max_iter=MI, solver="mu", beta_loss="kullback-leibler")
            sk4.fit_transform(np.maximum(X_rand, 0))
            ev(sk4.components_, "T4_randomFS+KL", t0)

            # T5: High-variance FS + KL
            var_scores = np.var(X_mix, axis=1)
            top_idx = np.argsort(var_scores)[::-1][:int(sel_tp.sum())]
            X_hv = X_mix[top_idx]
            t0 = time.time()
            sk5 = skNMF(n_components=K, init="random", random_state=rep,
                        max_iter=MI, solver="mu", beta_loss="kullback-leibler")
            sk5.fit_transform(np.maximum(X_hv, 0))
            ev(sk5.components_, "T5_highvarFS+KL", t0)

            # T6: THUNDER FS + RIPHAMMER
            dist_sel = distances[sel_tp]
            t0 = time.time()
            rip6 = riphammer.MultibandNMF(
                n_components=K, max_iter=MI, random_state=rep,
                mode="single", normalize_h=True, normalize_bands=True,
            )
            rip6.fit(X_sel, dist_sel, verbose=False)
            ev(rip6.H_, "T6_thunderFS+RIPHAMMER", t0)

        # === §3: β-divergence ===
        for beta_val, bname in [(1.0, "KL"), (1.5, "b1.5")]:
            for bnorm in [True, False]:
                tag = f"Y" if bnorm else "N"
                name = f"β{bname}_bands{tag}"
                t0 = time.time()
                model = BetaMultibandNMF(
                    n_components=K, beta=beta_val, max_iter=MI,
                    random_state=rep, normalize_h=True,
                    normalize_bands=bnorm,
                )
                model.fit(X_mix, distances, verbose=False)
                ev(model.H_, name, t0)

        # === §2: Feature selection ===
        for fs_m in ["entropy", "top_two", "gini"]:
            for fs_f in [0.05, 0.15, 0.30]:
                name = f"FS_{fs_m}_{int(fs_f*100)}pct"
                t0 = time.time()
                model = TwoStageNMF(
                    n_components=K, beta=2.0, max_iter=MI,
                    random_state=rep, fs_method=fs_m,
                    fs_scope="per_band", fs_fraction=fs_f,
                )
                model.fit(X_mix, distances, verbose=False)
                ev(model.H_, name, t0,
                   {"n_selected": int(model.selected_features_.sum())})

        # FS + KL combos
        for fs_f in [0.05, 0.15, 0.30]:
            name = f"FS_ent+KL_{int(fs_f*100)}pct"
            t0 = time.time()
            model = TwoStageNMF(
                n_components=K, beta=1.0, max_iter=MI,
                random_state=rep, fs_method="entropy",
                fs_scope="per_band", fs_fraction=fs_f,
            )
            model.fit(X_mix, distances, verbose=False)
            ev(model.H_, name, t0,
               {"n_selected": int(model.selected_features_.sum())})

        # === §4: Anchor estimation ===
        for nn in [1, 5, 10, 25, 50]:
            name = f"Anchor_nn{nn}"
            t0 = time.time()
            try:
                _, profiles = robust_spa(X_mix, K, n_neighbors=nn)
                H_a, info = estimate_H_from_anchors(profiles)
                ev(H_a, name, t0, {"success": info["success"]})
            except Exception as e:
                r = {"method": name, "repeat": rep, "MAE": np.nan,
                     "error": str(e), "elapsed_seconds": time.time()-t0}
                all_results.append(r)
                print(f"  {name:28s}: FAILED ({e})", flush=True)

        # Anchor + NMF
        t0 = time.time()
        try:
            _, profiles = robust_spa(X_mix, K, n_neighbors=10)
            H_anchor, _ = estimate_H_from_anchors(profiles)
            hybrid = HybridNMF(
                n_components=K, max_iter=MI, random_state=rep,
                init_method="anchor", beta=2.0,
            )
            hybrid.fit(X_mix, distances, verbose=False)
            ev(hybrid.H_, "Anchor+Frob_NMF", t0)
        except Exception:
            pass

        # === §5: Shared-specific ===
        for bg in ["minimum", "lower_quantile", "robust_lower"]:
            name = f"Shared_{bg}"
            t0 = time.time()
            model = SharedSpecificNMF(
                n_components=K, max_iter=MI, random_state=rep,
                background_method=bg,
            )
            model.fit(X_mix, distances, verbose=False)
            ev(model.H_, name, t0)

        for l1 in [0.001, 0.01, 0.1]:
            name = f"Shared_min+L1={l1}"
            t0 = time.time()
            model = SharedSpecificNMF(
                n_components=K, max_iter=MI, random_state=rep,
                background_method="minimum", l1_penalty=l1,
            )
            model.fit(X_mix, distances, verbose=False)
            ev(model.H_, name, t0)

        # === §6: Adaptive band weights ===
        for wm in ["coverage", "variability", "lowrank_signal"]:
            name = f"Weight_{wm}"
            t0 = time.time()
            model = WeightedMultibandNMF(
                n_components=K, max_iter=MI, random_state=rep,
                weight_method=wm,
            )
            model.fit(X_mix, distances, verbose=False)
            ev(model.H_, name, t0)

        for gamma in [0.25, 0.5, 0.75, 1.0]:
            name = f"Weight_cov_g{gamma}"
            t0 = time.time()
            from experimental.weighted_band_nmf import compute_band_weights
            bw = compute_band_weights(X_mix, distances, method="coverage",
                                      gamma=gamma)
            model = WeightedMultibandNMF(
                n_components=K, max_iter=MI, random_state=rep,
                band_weights=bw,
            )
            model.fit(X_mix, distances, verbose=False)
            ev(model.H_, name, t0)

        # === §7: Key hybrid combinations ===
        hybrids = [
            ("R3_FS+KL", dict(fs_method="entropy", beta=1.0,
                              fs_fraction=0.15)),
            ("R6_FS+KL+Anchor", dict(fs_method="entropy", beta=1.0,
                                     init_method="anchor", fs_fraction=0.15)),
            ("R7_Shared+Frob", dict(background_method="minimum", beta=2.0)),
            ("R8_FS+KL+Shared", dict(fs_method="entropy", beta=1.0,
                                     background_method="minimum",
                                     fs_fraction=0.15)),
            ("R10_FS+KL+Weight", dict(fs_method="entropy", beta=1.0,
                                      weight_method="variability",
                                      fs_fraction=0.15)),
            ("R12_full_hybrid", dict(fs_method="entropy", beta=1.0,
                                     init_method="anchor",
                                     background_method="minimum",
                                     weight_method="variability",
                                     fs_fraction=0.15)),
        ]
        for name, cfg in hybrids:
            t0 = time.time()
            try:
                model = HybridNMF(n_components=K, max_iter=MI,
                                  random_state=rep, **cfg)
                model.fit(X_mix, distances, verbose=False)
                ev(model.H_, name, t0)
            except Exception as e:
                r = {"method": name, "repeat": rep, "MAE": np.nan,
                     "error": str(e), "elapsed_seconds": time.time()-t0}
                all_results.append(r)
                print(f"  {name:28s}: FAILED", flush=True)

        # === Official THUNDER (R) ===
        if args.include_thunder_r:
            print("  Running official THUNDER (R)...", flush=True)
            t0 = time.time()
            H_tr, _, _ = run_thunder_r(
                X_mix, feature_names, contact_types, K, nrun=1,
                tag=f"r{rep}"
            )
            if H_tr is not None:
                ev(H_tr, "THUNDER_R_official", t0)

        # Save after each repeat
        df = pd.DataFrame(all_results)
        df.to_csv(outfile, index=False)

    # Final summary
    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}")
    print(f"SCREENING SUMMARY ({chrom_str}, mean over {args.n_repeats} repeats)")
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
