#!/usr/bin/env python3
"""Round 5: Head-to-head RIPHAMMER vs THUNDER R comparison.

Combines RIPHAMMER results on seeds 10000-19000 with THUNDER R results
on the same seeds, and computes paired statistical tests.

Usage:
  python -I src/round5_head_to_head.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

RESULTDIR = "results/round5"
PLOTDIR = "plot/round5"


def main():
    rip_csv = os.path.join(RESULTDIR, "riphammer_round4_seeds",
                           "riphammer_round4_seeds.csv")
    thu_csv = os.path.join(RESULTDIR, "thunder_official",
                           "thunder_r_fullgenome.csv")

    if not os.path.exists(rip_csv):
        print("RIPHAMMER results not yet available")
        return
    if not os.path.exists(thu_csv):
        print("THUNDER R results not yet available")
        return

    rip = pd.read_csv(rip_csv)
    thu = pd.read_csv(thu_csv)

    print("=" * 60)
    print("RIPHAMMER vs THUNDER R Head-to-Head Comparison")
    print("=" * 60)

    # Find common seeds
    rip_c3 = rip[rip.method == "RIPHAMMER_C3"].set_index("seed")
    rip_c4 = rip[rip.method == "RIPHAMMER_C4"].set_index("seed")
    thu_n1 = thu[thu.method == "THUNDER_R_nrun1"].set_index("seed")
    thu_n5 = thu[thu.method == "THUNDER_R_nrun5"].set_index("seed")

    # Compare RIPHAMMER C3 vs THUNDER nrun=1
    common_seeds_n1 = sorted(set(rip_c3.index) & set(thu_n1.index))
    if common_seeds_n1:
        print(f"\n--- RIPHAMMER C3 vs THUNDER R nrun=1 ({len(common_seeds_n1)} seeds) ---")
        print(f"{'Seed':>8s}  {'RIP_C3':>8s}  {'THU_n1':>8s}  {'Diff':>8s}  {'Winner':>10s}  {'Speed':>6s}")
        rip_wins = 0
        for s in common_seeds_n1:
            r = rip_c3.loc[s, "MAE"]
            t = thu_n1.loc[s, "MAE"]
            diff = r - t
            winner = "RIPHAMMER" if r < t else "THUNDER"
            if r < t:
                rip_wins += 1
            rt = rip_c3.loc[s, "elapsed_seconds"]
            tt = thu_n1.loc[s, "elapsed_seconds"]
            speed = f"{tt/rt:.1f}x"
            print(f"{int(s):>8d}  {r:>8.5f}  {t:>8.5f}  {diff:>+8.5f}  {winner:>10s}  {speed:>6s}")

        rip_maes = np.array([rip_c3.loc[s, "MAE"] for s in common_seeds_n1])
        thu_maes = np.array([thu_n1.loc[s, "MAE"] for s in common_seeds_n1])
        print(f"\nRIPHAMMER C3: mean={rip_maes.mean():.5f} ± {rip_maes.std():.5f}")
        print(f"THUNDER nrun=1: mean={thu_maes.mean():.5f} ± {thu_maes.std():.5f}")
        print(f"Win rate: RIPHAMMER {rip_wins}/{len(common_seeds_n1)}")

        rip_speed = np.array([rip_c3.loc[s, "elapsed_seconds"] for s in common_seeds_n1])
        thu_speed = np.array([thu_n1.loc[s, "elapsed_seconds"] for s in common_seeds_n1])
        print(f"Speed advantage: {thu_speed.mean()/rip_speed.mean():.1f}× faster")

        if len(common_seeds_n1) >= 5:
            stat, p = stats.wilcoxon(rip_maes, thu_maes, alternative='less')
            d_vals = thu_maes - rip_maes
            d = d_vals.mean() / d_vals.std() if d_vals.std() > 0 else 0
            print(f"Wilcoxon (RIPHAMMER < THUNDER): stat={stat}, p={p:.6f}")
            print(f"Cohen's d: {d:.3f}")

    # Compare RIPHAMMER C4 vs THUNDER nrun=1
    common_seeds_c4 = sorted(set(rip_c4.index) & set(thu_n1.index))
    if common_seeds_c4:
        print(f"\n--- RIPHAMMER C4 vs THUNDER R nrun=1 ({len(common_seeds_c4)} seeds) ---")
        rip_maes = np.array([rip_c4.loc[s, "MAE"] for s in common_seeds_c4])
        thu_maes = np.array([thu_n1.loc[s, "MAE"] for s in common_seeds_c4])
        print(f"RIPHAMMER C4: mean={rip_maes.mean():.5f} ± {rip_maes.std():.5f}")
        print(f"THUNDER nrun=1: mean={thu_maes.mean():.5f} ± {thu_maes.std():.5f}")
        rip_wins = int(np.sum(rip_maes < thu_maes))
        print(f"Win rate: RIPHAMMER C4 {rip_wins}/{len(common_seeds_c4)}")
        if len(common_seeds_c4) >= 5:
            stat, p = stats.wilcoxon(rip_maes, thu_maes, alternative='less')
            d_vals = thu_maes - rip_maes
            d = d_vals.mean() / d_vals.std() if d_vals.std() > 0 else 0
            print(f"Wilcoxon (RIPHAMMER < THUNDER): stat={stat}, p={p:.6f}")
            print(f"Cohen's d: {d:.3f}")

    # Compare RIPHAMMER C3 vs THUNDER nrun=5
    common_seeds_n5 = sorted(set(rip_c3.index) & set(thu_n5.index))
    if common_seeds_n5:
        print(f"\n--- RIPHAMMER C3 vs THUNDER R nrun=5 ({len(common_seeds_n5)} seeds) ---")
        rip_maes = np.array([rip_c3.loc[s, "MAE"] for s in common_seeds_n5])
        thu_maes = np.array([thu_n5.loc[s, "MAE"] for s in common_seeds_n5])
        print(f"RIPHAMMER C3: mean={rip_maes.mean():.5f} ± {rip_maes.std():.5f}")
        print(f"THUNDER nrun=5: mean={thu_maes.mean():.5f} ± {thu_maes.std():.5f}")
        rip_wins = int(np.sum(rip_maes < thu_maes))
        print(f"Win rate: RIPHAMMER C3 {rip_wins}/{len(common_seeds_n5)}")

    # Save results
    outdir = os.path.join(RESULTDIR, "head_to_head")
    os.makedirs(outdir, exist_ok=True)

    comparison_rows = []
    for s in common_seeds_n1 if common_seeds_n1 else []:
        comparison_rows.append({
            "seed": s,
            "RIPHAMMER_C3_MAE": rip_c3.loc[s, "MAE"],
            "RIPHAMMER_C4_MAE": rip_c4.loc[s, "MAE"] if s in rip_c4.index else np.nan,
            "THUNDER_nrun1_MAE": thu_n1.loc[s, "MAE"],
            "THUNDER_nrun5_MAE": thu_n5.loc[s, "MAE"] if s in thu_n5.index else np.nan,
            "RIPHAMMER_time": rip_c3.loc[s, "elapsed_seconds"],
            "THUNDER_nrun1_time": thu_n1.loc[s, "elapsed_seconds"],
        })

    if comparison_rows:
        comp_df = pd.DataFrame(comparison_rows)
        comp_df.to_csv(os.path.join(outdir, "head_to_head.csv"), index=False)
        print(f"\nSaved to {outdir}/head_to_head.csv")

    # Generate plot
    if common_seeds_n1 and len(common_seeds_n1) >= 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        seeds = common_seeds_n1
        x = np.arange(len(seeds))
        w = 0.2

        ax = axes[0]
        ax.bar(x - w, [rip_c3.loc[s, "MAE"] for s in seeds], w, label="RIPHAMMER C3", color="#2ecc71")
        ax.bar(x, [rip_c4.loc[s, "MAE"] for s in seeds], w, label="RIPHAMMER C4", color="#27ae60")
        ax.bar(x + w, [thu_n1.loc[s, "MAE"] for s in seeds], w, label="THUNDER nrun=1", color="#e74c3c")
        if common_seeds_n5:
            ax.bar(x + 2*w, [thu_n5.loc[s, "MAE"] if s in thu_n5.index else 0 for s in seeds],
                   w, label="THUNDER nrun=5", color="#c0392b", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([int(s) for s in seeds], fontsize=8)
        ax.set_xlabel("Seed")
        ax.set_ylabel("MAE")
        ax.set_title("Head-to-head: MAE comparison")
        ax.legend(fontsize=7)

        ax = axes[1]
        rip_times = [rip_c3.loc[s, "elapsed_seconds"] for s in seeds]
        thu_times = [thu_n1.loc[s, "elapsed_seconds"] for s in seeds]
        ax.bar(x - w/2, rip_times, w, label="RIPHAMMER", color="#2ecc71")
        ax.bar(x + w/2, thu_times, w, label="THUNDER nrun=1", color="#e74c3c")
        ax.set_xticks(x)
        ax.set_xticklabels([int(s) for s in seeds], fontsize=8)
        ax.set_xlabel("Seed")
        ax.set_ylabel("Time (seconds)")
        ax.set_title("Computation time comparison")
        ax.legend(fontsize=7)

        ax = axes[2]
        rip_maes = [rip_c3.loc[s, "MAE"] for s in seeds]
        thu_maes = [thu_n1.loc[s, "MAE"] for s in seeds]
        max_val = max(max(rip_maes), max(thu_maes)) * 1.1
        ax.scatter(thu_maes, rip_maes, s=50, c="#3498db", zorder=5)
        ax.plot([0, max_val], [0, max_val], "k--", alpha=0.3, label="Equal")
        for i, s in enumerate(seeds):
            ax.annotate(str(int(s)), (thu_maes[i], rip_maes[i]),
                        fontsize=7, textcoords="offset points", xytext=(5, 5))
        ax.set_xlabel("THUNDER R nrun=1 MAE")
        ax.set_ylabel("RIPHAMMER C3 MAE")
        ax.set_title("Paired comparison")
        ax.legend(fontsize=8)
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.set_aspect("equal")

        plt.tight_layout()
        outpath = os.path.join(PLOTDIR, "head_to_head.png")
        plt.savefig(outpath, dpi=150)
        plt.close()
        print(f"Plot saved to {outpath}")


if __name__ == "__main__":
    main()
