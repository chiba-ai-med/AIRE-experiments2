#!/usr/bin/env python3
"""Plot NNLS contact map reconstruction comparison."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHOD_COLORS = {
    'RIPHAMMER': '#2196F3',
    'StdNMF': '#4CAF50',
    'THUNDER': '#FF9800',
}


def main():
    thunder_dir = "output/additional_experiments/thunder_unified"
    nnls_path = os.path.join(thunder_dir, "nnls_reconstruction.json")

    with open(nnls_path) as f:
        data = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    methods_native = ["RIPHAMMER", "StdNMF"]
    methods_nnls = ["RIPHAMMER_NNLS", "StdNMF_NNLS", "THUNDER_NNLS"]

    for idx, (metric_suffix, ylabel) in enumerate([("_f1", "TAD Boundary F1"),
                                                     ("_insul_r", "Insulation Score r")]):
        ax = axes[idx]

        labels = []
        vals_list = []
        colors = []

        for m in methods_native:
            key = f"A_{m}{metric_suffix}"
            if key in data:
                v = [x for x in data[key] if x is not None]
                labels.append(f"{m}\n(native W)")
                vals_list.append(v)
                colors.append(METHOD_COLORS.get(m, '#999'))

        for m in methods_nnls:
            key = f"C_{m}{metric_suffix}"
            if key in data:
                v = [x for x in data[key] if x is not None]
                base = m.replace("_NNLS", "")
                labels.append(f"{base}\n(NNLS W)")
                vals_list.append(v)
                colors.append(METHOD_COLORS.get(base, '#999'))

        bp = ax.boxplot(vals_list, patch_artist=True,
                        widths=0.6, showfliers=False)
        ax.set_xticklabels(labels, fontsize=9)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for median in bp['medians']:
            median.set_color('black')
            median.set_linewidth(2)

        for i, v in enumerate(vals_list):
            ax.text(i + 1, np.median(v) + 0.01, f'{np.median(v):.3f}',
                    ha='center', fontsize=9, fontweight='bold')

        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)

    fig.suptitle('Contact Map Reconstruction: Native W vs NNLS W',
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    out = os.path.join(thunder_dir, "nnls_reconstruction.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[saved] {out}")

    out2 = "output/additional_experiments/plots/nnls_reconstruction.png"
    os.makedirs(os.path.dirname(out2), exist_ok=True)
    import shutil
    shutil.copy2(out, out2)
    print(f"[copied] {out2}")


if __name__ == "__main__":
    main()
