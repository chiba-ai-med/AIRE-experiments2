# 主張-根拠対応表（検証担当用）

| # | 原稿の記述 | セクション | 根拠データの位置 | 検証コマンド |
|---|---|---|---|---|
| 1 | RIPHAMMER MAE=0.022, mean r=0.999 | Results §2, Abstract | `output/simulation_100000/comparison_results_final.npz` → pred_riphammer, true_frac | `python3 -I -c "import numpy as np; d=np.load('output/simulation_100000/comparison_results_final.npz'); ..."` |
| 2 | THUNDER MAE=0.064, r=0.990 | Results §2 | `output/simulation_100000/thunder_H_fullgenome_v2.tsv` | `python3 -I` with `pd.read_csv(..., index_col=0).values.T` → component matching via Hungarian |
| 3 | Standard NMF MAE=0.011, r=1.000, pure sep=2/4 | Results §2 | same file → pred_stdnmf | same script |
| 4 | PCA MAE=0.193, r=0.621 | Results §2 | same file → pred_pca | same script |
| 5 | Pure separation: RIPHAMMER 4/4, THUNDER 4/4, Std NMF 2/4, PCA 3/4 | Results §2 | `src/plot_method_comparison_4way.py` line 61 | manual check of pure_seps dict |
| 6 | TAD F1: RIPHAMMER 0.79, Std NMF 0.73 (THUNDER excluded: F1=0.03 due to sparse W) | Results §3 | `output/simulation_100000/tad_comparison_v2.npz` → {method}_f1 | `python3 -I -c "import numpy as np; d=np.load('output/simulation_100000/tad_comparison_v2.npz'); print(np.nanmean(d['RIPHAMMER_f1']))"` |
| 7 | TAD Precision: RIPHAMMER 0.89, Std NMF 0.75 | Results §3 | same file → {method}_precision | same approach |
| 8 | TAD Recall: RIPHAMMER 0.72, Std NMF 0.73 | Results §3 | same file → {method}_recall | same approach |
| 9 | Insulation r median: RIPHAMMER 0.95, Std NMF 0.86 (THUNDER −0.11, excluded) | Results §3 | same file → {method}_insul_corr | `np.median(d['RIPHAMMER_insul_corr'])` |
| 10 | GAGE-seq: MAE=0.057, mean r=0.978 | Results §4, Abstract | `data/scHiC/gage_seq/evaluation/evaluation.tsv` | `cat data/scHiC/gage_seq/evaluation/evaluation.tsv` |
| 11 | GAGE-seq per-type: excitatory r=0.943, inhibitory r=0.997, oligo r=0.995 | Results §4 | same file → corr_Excitatory, corr_Inhibitory, corr_Oligodendrocyte | same |
| 12 | Droplet Hi-C K=20: MAE=0.030, mean r=0.724 | Results §4 | `data/scHiC/droplet_hic/evaluation/evaluation.tsv` | same |
| 13 | Droplet Hi-C merged K=5: MAE=0.083, mean r=0.755 | Results §4, Abstract | `data/scHiC/droplet_hic_merged/evaluation/evaluation.tsv` | same |
| 14 | mTEC comp0 loading 0.82 | Results §5 | `output/nmf_100000/H_nmf_k8.tsv` col 11 (mTEC_WT) | `python3 -I -c "import numpy as np; H=np.loadtxt('output/nmf_100000/H_nmf_k8.tsv',delimiter='\t'); H_frac=H/H.sum(axis=0,keepdims=True); print(H_frac[:,11])"` |
| 15 | Brain comp5 loadings 0.86-0.92 | Results §5 | same file cols 12-14 (Bonev_ES/NPC/CN) | same approach |
| 16 | CD4_SP comp2 loading 0.93 | Results §5 | same file col 0 (CD4_SP) | same |
| 17 | DN comp6 loading 0.84 | Results §5 | same file col 2 (DN) | same |
| 18 | Treg trajectory: comp7 0.95, comp4 0.95, comp1 0.94 | Results §5 | same file cols 8,9,10 (Treg_precursor, Foxp3low, Foxp3neg) | same |
| 19 | N=1,232,364 features | Methods | `output/simulation_100000/X_bulk.npy` shape[0] | `python3 -c "import numpy as np; print(np.load('output/simulation_100000/X_bulk.npy').shape)"` |
| 20 | 25,000 bins at 100kb | Background, Methods | mm10 autosome total ~2.5Gb / 100kb | calculation |
| 21 | True fractions: equal 0.25×4, CD4_dom 0.70/0.10/0.10/0.10, etc. | Methods | `output/simulation_100000/comparison_results_final.npz` → true_frac | `print(d['true_frac'])` |
| 22 | GAGE-seq 9,047 cells | Results §4 | `data/scHiC/gage_seq/metadata/cell_annotations.tsv` | `wc -l` |
| 23 | Droplet Hi-C 6,211 cells | Results §4 | `data/scHiC/droplet_hic/metadata/cell_annotations.tsv` | `wc -l` |
| 24 | Merged categories: Excitatory 9 types, Inhibitory 6, Astrocyte 1, Oligo 2, Other_glia 2 | Results §4, Methods | `data/scHiC/droplet_hic_merged/merge_map.json` | `cat merge_map.json` |
| 25 | 15 samples in mTEC analysis | Results §5, Methods | `output/nmf_100000/cells.tsv` | `wc -l` |
| 26 | RIPHAMMER per-scenario MAE range 0.018-0.025 | Results §2 | comparison_results_final.npz per-scenario computation | script needed |
| 27 | Eval B: RIPHAMMER MAE=0.063, THUNDER MAE=0.064 (comparable) | Results §2 | `output/additional_experiments/thunder_unified/summary.csv` row eval=B | `grep '^B,' summary.csv` |
| 28 | Eval B: StdNMF MAE=0.121 (worst under common norm) | Results §2 | same file | same |
| 29 | THUNDER H_pure condition number = 1.0, NNLS doesn't help | Results §2 | `src/thunder_unified_comparison.py` output | Eval A ≈ Eval C for THUNDER |
| 30 | RIPHAMMER native W: median TAD F1=0.808, insul r=0.953 | Results §3 | `output/additional_experiments/thunder_unified/nnls_reconstruction.json` → A_RIPHAMMER_* | `np.median(d['A_RIPHAMMER_f1'])` |
| 31 | RIPHAMMER+NNLS W: median F1=0.909, insul r=0.978 | Results §3 | same file → C_RIPHAMMER_NNLS_* | same approach |
| 32 | StdNMF native/NNLS W: median F1=0.785, insul r≈0.79 (no improvement from NNLS) | Results §3 | same file → A_StdNMF_* and C_StdNMF_NNLS_* | same approach |
| 33 | THUNDER+NNLS W: median F1=0.991, insul r=1.000 (best) | Results §3 | same file → C_THUNDER_NNLS_* | same approach |
| 34 | Permutation test: all datasets p<0.01 for MAE | Results §4, Suppl | `output/additional_experiments/phase2_hungarian/permtest_*.json` | `python3 -I -c "import json; ..."` |
| 35 | GAGE-seq permutation: obs r=0.978, null mean=0.228, p<0.0001 | Results §4, Suppl | `permtest_gage_seq_K3.json` | same |
| 36 | Droplet merged K=5 permutation: obs r=0.755, null mean=0.279, p<0.0001 | Results §4, Suppl | `permtest_droplet_merged_K5.json` | same |
| 37 | Droplet K=20 permutation: obs r=0.724, null mean=0.443, p=0.001 | Results §4, Suppl | `permtest_droplet_K20.json` | same |
| 38 | StdNMF correlation not significant (p=0.057) | Results §2, Suppl | `permtest_simulation_StdNMF_K4.json` | same |
| 39 | Reference-free (C): RIPHAMMER MAE=0.064 vs StdNMF MAE=0.112 at M=20,α=0.5 (p<0.0001) | Results §reffree, Suppl | `output/additional_experiments/phase3_reffree/results.csv` | `python3 -I -c "import pandas; df=pandas.read_csv(...); ..."` |
| 40 | Reference-free: accuracy improves with M (MAE 0.136→0.069 from M=6→40) | Results §reffree, FigS20 | same CSV, group by M | same |
| 41 | Band-wise L1 norm: MAE=0.082 vs raw=0.134 (39% improvement) | Results §ablation, FigS21 | same CSV, condition='ablation' | same |
| 42 | Random-band norm same as global (MAE=0.131) → distance structure is essential | Results §ablation | same CSV, normalization='random_band' | same |
| 43 | Coarse-band norm improves with finer grouping (coarse-10: MAE=0.074) | Results §ablation | same CSV, coarse_* rows | same |
| 44 | Single-matrix ≡ multi-band mode (identical MAE=0.078, r=0.842) | Results §ablation, FigS23 | same CSV, condition='mode_comparison' | same |
| 45 | Multi-band: 60% less memory (246 vs 611 MB), 25% faster (50 vs 67 s) | Results §ablation | same CSV, peak_memory_MB and elapsed_seconds columns | same |
| 46 | Split-half GAGE-seq: insulation r median=0.955, TAD F1=0.759 | Results §split-half, FigS24 | `output/additional_experiments/phase5_splitcell/gage_seq/split_half_results.csv` | `python3 -I -c "import pandas; ..."` |
| 47 | Split-half: 5 splits consistent (insul_r range 0.947-0.959) | Results §split-half | same CSV, group by split | same |
| 48 | Split-half: raw contact_r=0.370 (low due to Poisson noise), insul robust | Results §split-half | same CSV | same |
| 49 | Split-half Droplet merged K=5: insul_r=0.898, TAD F1=0.683 | Results §split-half, FigS25 | `output/additional_experiments/phase5_splitcell/droplet_merged/split_half_results.csv` | same |
| 50 | Split-half K=3→K=5: graceful degradation (insul_r 0.955→0.898) | Results §split-half | both CSVs | same |
| 51 | Reference-free RIPHAMMER vs StdNMF: M≥20 p<0.01 | Round2 §1, Suppl | `results/reference_free/reffree_comparison.csv` | `python3 -I src/round2_statistics.py` |
| 52 | Pure-free reconstruction: RIPHAMMER insul_r=0.990 ≥ with-pure 0.978 | Round2 §2 | `results/contact_reconstruction/purefree_reconstruction.csv` | `cat` |
| 53 | Cell-level split: Group B independent insul_r=0.996, TAD F1=0.961 | Round2 §3 | `results/cell_split/cell_split_gage_seq.csv` | `cat` |
| 54 | Band width: all band methods > StdNMF (MAE 0.073-0.087 vs 0.114) | Round2 §4 | `results/band_width/bandwidth_summary.csv` | `cat` |
| 55 | LOBO: MAE variation <1% when any band removed | Round2 §5 | `results/band_mechanism/leave_one_band_out.csv` | `cat` |
| 56 | Distance-range: improvement 22%→61% from near to all | Round2 §5 | `results/band_mechanism/distance_range_nmf.csv` | `cat` |
| 57 | Objective contribution: signal varies 4 orders of magnitude by distance | Round2 §5 | `results/band_mechanism/objective_contribution_by_band.csv` | `cat` |
| 58 | THUNDER 63-77× slower than RIPHAMMER (5187s vs 67s at 19chr) | Round2 §6 | `results/scalability/benchmark_results.csv` | `grep THUNDER` |
| 59 | RIPHAMMER multiband: 60% less memory (246MB vs 611MB) | Round2 §6 | same | `grep multi` |
| 60 | Wilcoxon minimum p with n=10: 0.001953 (not <0.001) | Round2 §7.1 | `results/statistics/reffree_wilcoxon.csv` | `cat` |
