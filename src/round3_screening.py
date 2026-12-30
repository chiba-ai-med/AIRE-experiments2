#!/usr/bin/env python3
"""Round 3 §2-6: Small-scale screening of all improvement methods.

Runs on full genome data (1.2M features) with M=20, α=1.0, 5 repeats.
Tests all five improvement categories:
  1. Feature selection (entropy, top_two, gini × per_band × 5/15/30%)
  2. β-divergence (β=2.0, 1.5, 1.0 × with/without band norm)
  3. Anchor estimation (SPA, robust, distance-aware)
  4. Shared-specific (min bg, lower quantile, L1=0.01)
  5. Adaptive band weights (coverage, variability, lowrank)
  + Key hybrid combinations

Usage:
  python -I src/round3_screening.py --sim-dir output/simulation_100000 \
    --outdir results/round3 --n-repeats 5

  # Quick test:
  python -I src/round3_screening.py --sim-dir output/simulation_100000 \
    --outdir results/round3 --n-repeats 1 --quick
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1, generate_mixtures
)
from experimental.beta_nmf import BetaMultibandNMF
from experimental.feature_selection import (
    entropy_specificity, max_loading_ratio, top_two_margin,
    gini_coefficient, select_features, filter_low_count,
)
from experimental.anchor_nmf import (
    successive_projection, robust_spa, distance_aware_anchors,
    estimate_H_from_anchors,
)
from experimental.shared_specific_nmf import SharedSpecificNMF
from experimental.weighted_band_nmf import WeightedMultibandNMF
from experimental.hybrid_nmf import TwoStageNMF, HybridNMF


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
    pure_types = ["CD4_SP_thymocyte", "DN_thymocyte",
                  "DP_thymocyte", "Mature_Treg_GFP"]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    X_pure = X_bulk[:, pure_idx]
    return X_pure, distances


def evaluate(H_est, true_fracs, method_name, elapsed, rep, extra=None):
    """Standard evaluation returning a result dict."""
    H_norm = normalize_H_colsum1(H_est)
    H_T = H_norm.T  # (M, K)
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


def run_baseline_riphammer(X_mix, distances, K, seed):
    import riphammer
    model = riphammer.MultibandNMF(
        n_components=K, max_iter=500, random_state=seed,
        mode="single", normalize_h=True, normalize_bands=True,
    )
    model.fit(X_mix, distances, verbose=False)
    return model.H_, model.get_W_full()


def run_stdnmf(X_mix, K, seed):
    from sklearn.decomposition import NMF
    model = NMF(n_components=K, init="random", random_state=seed, max_iter=500)
    W = model.fit_transform(np.maximum(X_mix, 0))
    return model.components_, W


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--M", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading simulation data...", flush=True)
    X_pure, distances = load_simulation(args.sim_dir)
    K = X_pure.shape[1]
    print(f"  {X_pure.shape[0]} features, K={K}", flush=True)

    all_results = []
    outfile = os.path.join(args.outdir, "screening_results.csv")

    for rep in range(args.n_repeats):
        print(f"\n{'='*60}")
        print(f"Repeat {rep}/{args.n_repeats}")
        print(f"{'='*60}", flush=True)
        rng = np.random.RandomState(rep * 1000 + 42)
        X_mix, true_fracs = generate_mixtures(X_pure, args.M, args.alpha, rng)

        # === Baselines ===
        # StdNMF
        t0 = time.time()
        H, _ = run_stdnmf(X_mix, K, seed=rep)
        r = evaluate(H, true_fracs, "StdNMF", time.time()-t0, rep)
        all_results.append(r)
        print(f"  StdNMF:          MAE={r['MAE']:.4f} ({r['elapsed_seconds']:.0f}s)", flush=True)

        # RIPHAMMER baseline
        t0 = time.time()
        H, W_rip = run_baseline_riphammer(X_mix, distances, K, seed=rep)
        rip_elapsed = time.time()-t0
        r = evaluate(H, true_fracs, "RIPHAMMER", rip_elapsed, rep)
        all_results.append(r)
        print(f"  RIPHAMMER:       MAE={r['MAE']:.4f} ({r['elapsed_seconds']:.0f}s)", flush=True)

        # === §3: β-divergence ===
        for beta_val, bname in [(1.0, "KL"), (1.5, "β1.5")]:
            for bnorm in [True, False]:
                name = f"β{bname}_bands{'Y' if bnorm else 'N'}"
                t0 = time.time()
                model = BetaMultibandNMF(
                    n_components=K, beta=beta_val, max_iter=500,
                    random_state=rep, normalize_h=True,
                    normalize_bands=bnorm,
                )
                model.fit(X_mix, distances, verbose=False)
                r = evaluate(model.H_, true_fracs, name, time.time()-t0, rep)
                all_results.append(r)
                print(f"  {name:18s}: MAE={r['MAE']:.4f} ({r['elapsed_seconds']:.0f}s)", flush=True)

        # === §2: Feature selection (two-stage) ===
        fs_methods = ["entropy", "top_two", "gini"] if not args.quick else ["entropy"]
        fs_fracs = [0.05, 0.15, 0.30] if not args.quick else [0.15]

        for fs_m in fs_methods:
            for fs_f in fs_fracs:
                name = f"FS_{fs_m}_{int(fs_f*100)}pct"
                t0 = time.time()
                model = TwoStageNMF(
                    n_components=K, beta=2.0, max_iter=400,
                    random_state=rep, fs_method=fs_m,
                    fs_scope="per_band", fs_fraction=fs_f,
                )
                model.fit(X_mix, distances, verbose=False)
                r = evaluate(model.H_, true_fracs, name, time.time()-t0, rep,
                             {"n_selected": int(model.selected_features_.sum())})
                all_results.append(r)
                print(f"  {name:18s}: MAE={r['MAE']:.4f} "
                      f"(n_sel={r.get('n_selected', '?')}, "
                      f"{r['elapsed_seconds']:.0f}s)", flush=True)

        # FS + KL divergence combo
        for fs_f in [0.15, 0.30] if not args.quick else [0.15]:
            name = f"FS_ent+KL_{int(fs_f*100)}pct"
            t0 = time.time()
            model = TwoStageNMF(
                n_components=K, beta=1.0, max_iter=400,
                random_state=rep, fs_method="entropy",
                fs_scope="per_band", fs_fraction=fs_f,
            )
            model.fit(X_mix, distances, verbose=False)
            r = evaluate(model.H_, true_fracs, name, time.time()-t0, rep,
                         {"n_selected": int(model.selected_features_.sum())})
            all_results.append(r)
            print(f"  {name:18s}: MAE={r['MAE']:.4f} ({r['elapsed_seconds']:.0f}s)", flush=True)

        # === §4: Anchor estimation ===
        for nn in [5, 25] if not args.quick else [10]:
            name = f"Anchor_nn{nn}"
            t0 = time.time()
            try:
                _, profiles = robust_spa(X_mix, K, n_neighbors=nn)
                H_anchor, info = estimate_H_from_anchors(profiles)
                r = evaluate(H_anchor, true_fracs, name, time.time()-t0, rep,
                             {"success": info["success"]})
            except Exception as e:
                r = {"method": name, "repeat": rep, "MAE": np.nan,
                     "error": str(e), "elapsed_seconds": time.time()-t0}
            all_results.append(r)
            print(f"  {name:18s}: MAE={r.get('MAE', 'ERR'):.4f}" if not np.isnan(r.get("MAE", np.nan))
                  else f"  {name:18s}: FAILED", flush=True)

        # Anchor + NMF initialization
        name = "Anchor+Frob"
        t0 = time.time()
        try:
            _, profiles = robust_spa(X_mix, K, n_neighbors=10)
            H_anchor, _ = estimate_H_from_anchors(profiles)
            hybrid = HybridNMF(
                n_components=K, max_iter=400, random_state=rep,
                init_method="anchor", beta=2.0,
            )
            hybrid.fit(X_mix, distances, verbose=False)
            r = evaluate(hybrid.H_, true_fracs, name, time.time()-t0, rep)
        except Exception as e:
            r = {"method": name, "repeat": rep, "MAE": np.nan,
                 "error": str(e), "elapsed_seconds": time.time()-t0}
        all_results.append(r)
        if not np.isnan(r.get("MAE", np.nan)):
            print(f"  {name:18s}: MAE={r['MAE']:.4f}", flush=True)

        # === §5: Shared-specific ===
        for bg in ["minimum", "robust_lower"] if not args.quick else ["minimum"]:
            name = f"Shared_{bg}"
            t0 = time.time()
            model = SharedSpecificNMF(
                n_components=K, max_iter=400, random_state=rep,
                background_method=bg,
            )
            model.fit(X_mix, distances, verbose=False)
            r = evaluate(model.H_, true_fracs, name, time.time()-t0, rep)
            all_results.append(r)
            print(f"  {name:18s}: MAE={r['MAE']:.4f} ({r['elapsed_seconds']:.0f}s)", flush=True)

        # Shared + L1
        name = "Shared_min+L1"
        t0 = time.time()
        model = SharedSpecificNMF(
            n_components=K, max_iter=400, random_state=rep,
            background_method="minimum", l1_penalty=0.01,
        )
        model.fit(X_mix, distances, verbose=False)
        r = evaluate(model.H_, true_fracs, name, time.time()-t0, rep)
        all_results.append(r)
        print(f"  {name:18s}: MAE={r['MAE']:.4f} ({r['elapsed_seconds']:.0f}s)", flush=True)

        # === §6: Adaptive band weights ===
        for wm in ["coverage", "variability"] if not args.quick else ["variability"]:
            name = f"Weight_{wm}"
            t0 = time.time()
            model = WeightedMultibandNMF(
                n_components=K, max_iter=400, random_state=rep,
                weight_method=wm,
            )
            model.fit(X_mix, distances, verbose=False)
            r = evaluate(model.H_, true_fracs, name, time.time()-t0, rep)
            all_results.append(r)
            print(f"  {name:18s}: MAE={r['MAE']:.4f} ({r['elapsed_seconds']:.0f}s)", flush=True)

        # === Key hybrids ===
        hybrid_configs = [
            ("R3_FS+KL", {"fs_method": "entropy", "beta": 1.0,
                          "fs_scope": "per_band", "fs_fraction": 0.15}),
            ("R6_FS+KL+Anch", {"fs_method": "entropy", "beta": 1.0,
                               "init_method": "anchor",
                               "fs_scope": "per_band", "fs_fraction": 0.15}),
            ("R8_FS+KL+Bg", {"fs_method": "entropy", "beta": 1.0,
                             "background_method": "minimum",
                             "fs_scope": "per_band", "fs_fraction": 0.15}),
            ("R10_FS+KL+Wt", {"fs_method": "entropy", "beta": 1.0,
                              "weight_method": "variability",
                              "fs_scope": "per_band", "fs_fraction": 0.15}),
        ]
        if args.quick:
            hybrid_configs = hybrid_configs[:2]

        for name, cfg in hybrid_configs:
            t0 = time.time()
            try:
                model = HybridNMF(n_components=K, max_iter=400,
                                  random_state=rep, **cfg)
                model.fit(X_mix, distances, verbose=False)
                r = evaluate(model.H_, true_fracs, name, time.time()-t0, rep)
            except Exception as e:
                r = {"method": name, "repeat": rep, "MAE": np.nan,
                     "error": str(e), "elapsed_seconds": time.time()-t0}
            all_results.append(r)
            if not np.isnan(r.get("MAE", np.nan)):
                print(f"  {name:18s}: MAE={r['MAE']:.4f} ({r['elapsed_seconds']:.0f}s)", flush=True)
            else:
                print(f"  {name:18s}: FAILED", flush=True)

        # Save after each repeat
        df = pd.DataFrame(all_results)
        df.to_csv(outfile, index=False)

    # Summary
    df = pd.DataFrame(all_results)
    df.to_csv(outfile, index=False)
    print(f"\n{'='*60}")
    print("SCREENING SUMMARY (mean over repeats)")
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
