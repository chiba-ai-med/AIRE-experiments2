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
