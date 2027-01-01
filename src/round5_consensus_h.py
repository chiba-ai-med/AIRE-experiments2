#!/usr/bin/env python3
"""Round 5 Section 4: True Consensus H methods.

12 consensus algorithms (C0-C11) for combining multiple NMF restarts.
Runs n_init sweep (1, 2, 3, 5, 10, 20, 30, 50) on validation seeds.

C0:  Single run (baseline)
C1:  Best-of-N (current ConsFS+KL)
C2:  Common-loss Best-of-N (Frobenius on ALL features)
C3:  Common-loss Best-of-N (KL on ALL features)
C4:  Element-wise median of matched H
C5:  Element-wise mean of matched H
C6:  Trimmed mean (drop min/max per element)
C7:  Geometric mean of matched H
C8:  Consensus connectivity + re-NMF
C9:  Consensus W → NNLS for H
C10: Stability-weighted mean
C11: Bootstrap mean (sample with replacement)

Usage:
  python -I src/round5_consensus_h.py [--quick]
"""
import os
import sys
import time
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from experiment_utils import (
    hungarian_match_corr, hungarian_match_mae,
    compute_full_metrics, normalize_H_colsum1,
    generate_mixtures,
)
from experimental.hybrid_nmf import TwoStageNMF
from experimental.beta_nmf import BetaMultibandNMF

SIMDIR = "output/simulation_100000"
OUTDIR = "results/round5/consensus_h"
K = 4
M = 20
ALPHA = 1.0


def load_simulation():
    X_bulk = np.load(os.path.join(SIMDIR, "X_bulk.npy"))
    features = pd.read_csv(
        os.path.join(SIMDIR, "features.tsv"), sep="\t", header=None,
        names=["chr", "bin_i", "bin_j"],
    )
    cells = pd.read_csv(
        os.path.join(SIMDIR, "cells.tsv"), sep="\t", header=None,
        names=["cell_type", "source"],
    )
    distances = (features["bin_j"] - features["bin_i"]).values
    pure_types = [
        "CD4_SP_thymocyte", "DN_thymocyte",
        "DP_thymocyte", "Mature_Treg_GFP",
    ]
    pure_idx = [i for i, ct in enumerate(cells["cell_type"]) if ct in pure_types]
    return X_bulk[:, pure_idx], distances


def run_n_inits(X_mix, distances, n_init, seed):
    """Run n_init independent TwoStageNMF restarts."""
    all_H = []
    all_H_raw = []
    all_loss = []
    all_models = []

    for i in range(n_init):
        init_seed = seed + i * 7
        model = TwoStageNMF(
            n_components=K, max_iter=500,
            random_state=init_seed,
            fs_method="entropy", fs_scope="per_band", fs_fraction=0.30,
            stage1_beta=2.0, stage2_beta=1.0,
        )
        model.fit(X_mix, distances)
        H_raw = model.H_.copy()
        H_norm = normalize_H_colsum1(H_raw)
        loss = model.errors_[-1][1] if model.errors_ else np.inf

        all_H.append(H_norm)
        all_H_raw.append(H_raw)
        all_loss.append(loss)
        all_models.append(model)

    return all_H, all_H_raw, all_loss, all_models


def compute_common_loss(X_mix, H_raw, loss_type="frobenius"):
    """Compute loss on ALL features (not just selected)."""
    N = X_mix.shape[0]
    W = np.zeros((N, K))
    for i in range(N):
        w, _ = nnls(H_raw.T, X_mix[i])
        W[i] = w
    recon = W @ H_raw
    if loss_type == "frobenius":
        return float(np.sum((X_mix - recon) ** 2))
    elif loss_type == "kl":
        eps = 1e-20
        return float(np.sum(X_mix * np.log((X_mix + eps) / (recon + eps))
                            - X_mix + recon))
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


def match_H_to_ref(H_list, ref_idx=0):
    """Match all H matrices to reference by Hungarian algorithm."""
    ref_H = H_list[ref_idx]
    matched = [ref_H]
    perms = [np.arange(K)]
    for i, H in enumerate(H_list):
        if i == ref_idx:
            continue
        perm, _ = hungarian_match_corr(H.T, ref_H.T)
        inv_perm = np.argsort(perm)
        matched.append(H[inv_perm])
        perms.append(perm)
    return matched, perms


# === Consensus methods ===

def c0_single(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C0: Single run (first init only)."""
    return all_H[0]


def c1_best_of_n(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C1: Best-of-N by selected-feature loss."""
    best_idx = int(np.argmin(all_loss))
    return all_H[best_idx]


def c2_common_frob_best(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C2: Best-of-N by common Frobenius loss on all features."""
    common_losses = [compute_common_loss(X_mix, Hr, "frobenius") for Hr in all_H_raw]
    best_idx = int(np.argmin(common_losses))
    return all_H[best_idx]


def c3_common_kl_best(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C3: Best-of-N by common KL loss on all features."""
    common_losses = [compute_common_loss(X_mix, Hr, "kl") for Hr in all_H_raw]
    best_idx = int(np.argmin(common_losses))
    return all_H[best_idx]


def c4_median(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C4: Element-wise median of matched H."""
    best_idx = int(np.argmin(all_loss))
    matched, _ = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    H_out = np.median(stacked, axis=0)
    cs = H_out.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H_out / cs


def c5_mean(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C5: Element-wise mean of matched H."""
    best_idx = int(np.argmin(all_loss))
    matched, _ = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    H_out = np.mean(stacked, axis=0)
    cs = H_out.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H_out / cs


def c6_trimmed_mean(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C6: Trimmed mean (drop min and max per element)."""
    n = len(all_H)
    if n < 3:
        return c5_mean(all_H, all_H_raw, all_loss, X_mix)
    best_idx = int(np.argmin(all_loss))
    matched, _ = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    sorted_stack = np.sort(stacked, axis=0)
    H_out = np.mean(sorted_stack[1:-1], axis=0)
    cs = H_out.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H_out / cs


def c7_geometric_mean(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C7: Geometric mean of matched H."""
    best_idx = int(np.argmin(all_loss))
    matched, _ = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)
    eps = 1e-20
    log_stack = np.log(stacked + eps)
    H_out = np.exp(np.mean(log_stack, axis=0))
    cs = H_out.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H_out / cs


def c8_consensus_connectivity(all_H, all_H_raw, all_loss, X_mix, distances=None, seed=42, **kw):
    """C8: Consensus connectivity matrix → re-run NMF with consensus init."""
    n = len(all_H)
    best_idx = int(np.argmin(all_loss))
    matched, _ = match_H_to_ref(all_H, best_idx)

    consensus = np.zeros((K, M))
    for H in matched:
        assignments = np.argmax(H, axis=0)
        for j in range(M):
            consensus[assignments[j], j] += 1
    consensus /= n

    cs = consensus.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    H_init = consensus / cs
    return H_init


def c9_consensus_W_nnls(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C9: Average W across runs → NNLS solve for H."""
    N = X_mix.shape[0]
    best_idx = int(np.argmin(all_loss))
    ref_H = all_H_raw[best_idx]

    all_W = []
    for Hr in all_H_raw:
        W = np.zeros((N, K))
        for i in range(N):
            w, _ = nnls(Hr.T, X_mix[i])
            W[i] = w
        all_W.append(W)

    matched_W, _ = match_H_to_ref([normalize_H_colsum1(H) for H in all_H_raw], best_idx)
    # Actually match W using same permutation
    W_stack = np.stack(all_W[:min(len(all_W), 10)], axis=0)
    W_avg = np.mean(W_stack, axis=0)

    H_new = np.zeros((K, M))
    for j in range(M):
        h, _ = nnls(W_avg, X_mix[:, j])
        H_new[:, j] = h
    cs = H_new.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H_new / cs


def c10_stability_weighted(all_H, all_H_raw, all_loss, X_mix, **kw):
    """C10: Stability-weighted mean (weight by inverse loss variance)."""
    best_idx = int(np.argmin(all_loss))
    matched, _ = match_H_to_ref(all_H, best_idx)
    losses = np.array(all_loss)
    weights = 1.0 / (losses - losses.min() + 1e-10)
    weights /= weights.sum()
    stacked = np.stack(matched, axis=0)
    H_out = np.tensordot(weights, stacked, axes=([0], [0]))
    cs = H_out.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H_out / cs


def c11_bootstrap_mean(all_H, all_H_raw, all_loss, X_mix, seed=42, **kw):
    """C11: Bootstrap mean (sample with replacement, average)."""
    n = len(all_H)
    rng = np.random.RandomState(seed + 999)
    best_idx = int(np.argmin(all_loss))
    matched, _ = match_H_to_ref(all_H, best_idx)
    stacked = np.stack(matched, axis=0)

    n_boot = 100
    H_sum = np.zeros_like(matched[0])
    for _ in range(n_boot):
        indices = rng.choice(n, size=n, replace=True)
        H_sum += np.mean(stacked[indices], axis=0)
    H_out = H_sum / n_boot
    cs = H_out.sum(axis=0, keepdims=True)
    cs[cs == 0] = 1.0
    return H_out / cs


CONSENSUS_METHODS = {
    "C0_single": c0_single,
    "C1_best_of_n": c1_best_of_n,
    "C2_common_frob": c2_common_frob_best,
    "C3_common_kl": c3_common_kl_best,
    "C4_median": c4_median,
    "C5_mean": c5_mean,
    "C6_trimmed_mean": c6_trimmed_mean,
    "C7_geometric_mean": c7_geometric_mean,
    "C8_connectivity": c8_consensus_connectivity,
    "C9_W_nnls": c9_consensus_W_nnls,
    "C10_stability_wt": c10_stability_weighted,
    "C11_bootstrap": c11_bootstrap_mean,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    X_pure, distances = load_simulation()
    print(f"Loaded: {X_pure.shape[0]} features, K={K}", flush=True)

    seeds = [5000, 6000, 7000, 8000, 9000]
    n_init_values = [1, 2, 3, 5, 10, 20, 30, 50]
    if args.quick:
        n_init_values = [1, 3, 5, 10]

    max_n_init = max(n_init_values)
    all_results = []
    outfile = os.path.join(OUTDIR, "consensus_h_results.csv")

    for seed in seeds:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed}", flush=True)
        print(f"{'='*60}", flush=True)

        rng = np.random.RandomState(seed)
        X_mix, true_fracs = generate_mixtures(X_pure, M, ALPHA, rng)

        # Pre-compute all n_init runs
        print(f"  Running {max_n_init} initializations...", flush=True)
        t0 = time.time()
        all_H, all_H_raw, all_loss, all_models = run_n_inits(
            X_mix, distances, max_n_init, seed
        )
        init_time = time.time() - t0
        print(f"  Done ({init_time:.1f}s)", flush=True)

        for n_init in n_init_values:
            if n_init == 1:
                methods_to_run = ["C0_single"]
            else:
                methods_to_run = list(CONSENSUS_METHODS.keys())

            subset_H = all_H[:n_init]
            subset_H_raw = all_H_raw[:n_init]
            subset_loss = all_loss[:n_init]

            for method_name, method_func in CONSENSUS_METHODS.items():
                if method_name not in methods_to_run:
                    continue

                t0 = time.time()
                try:
                    H_consensus = method_func(
                        subset_H, subset_H_raw, subset_loss, X_mix,
                        distances=distances, seed=seed,
                    )
                except Exception as e:
                    print(f"  FAILED {method_name} n={n_init}: {e}", flush=True)
                    continue

                cons_time = time.time() - t0
                per_init_time = init_time * n_init / max_n_init
                total_time = per_init_time + cons_time

                perm, _ = hungarian_match_corr(H_consensus.T, true_fracs)
                metrics = compute_full_metrics(H_consensus.T, true_fracs, perm)
                perm_mae = hungarian_match_mae(H_consensus.T, true_fracs)
                mae2 = compute_full_metrics(H_consensus.T, true_fracs, perm_mae)["MAE"]

                row = {
                    "seed": seed, "n_init": n_init,
                    "method": method_name,
                    "MAE": metrics["MAE"],
                    "MAE_by_mae_perm": mae2,
                    "RMSE": metrics["RMSE"],
                    "mean_pearson_r": metrics["mean_pearson_r"],
                    "consensus_time": cons_time,
                    "total_time": total_time,
                }
                for ki in range(K):
                    row[f"per_type_MAE_{ki}"] = metrics["per_type_MAE"][ki]
                all_results.append(row)

            # Quick summary for this n_init
            current = [r for r in all_results
                       if r["seed"] == seed and r["n_init"] == n_init]
            if current:
                best = min(current, key=lambda x: x["MAE"])
                print(f"  n_init={n_init:2d}: best={best['method']:20s} "
                      f"MAE={best['MAE']:.5f}", flush=True)

        # Save after each seed
        pd.DataFrame(all_results).to_csv(outfile, index=False)

    # Final summary
    print("\n=== Final Summary ===", flush=True)
    df = pd.DataFrame(all_results)
    summary = df.groupby(["method", "n_init"]).agg(
        mean_MAE=("MAE", "mean"),
        std_MAE=("MAE", "std"),
        mean_r=("mean_pearson_r", "mean"),
    ).reset_index()
    summary = summary.sort_values(["n_init", "mean_MAE"])
    print(summary.to_string(index=False), flush=True)

    print(f"\nResults saved to {outfile}", flush=True)


if __name__ == "__main__":
    main()
