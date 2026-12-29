# Verification Report: RIPHAMMER Manuscript

Verification date: 2026-12-29 (initial), 2026-12-29 (audit update)
Verifier: Automated verification agent

---

## Audit Update (2026-12-29)

**3 件の重大な問題を発見・修正**:

### A. scHi-C 距離バンドバグ修正
`scHiC_fit.py` が `bin_j` を距離として使用していた（正: `bin_j - bin_i`）。修正後の値:
- GAGE-seq K=3: MAE 0.136→0.057, r 0.735→0.978
- Droplet K=20: MAE 0.034→0.030, r 0.415→0.724
- Droplet merged K=5: MAE 0.117→0.083, r 0.515→0.755

**下記 Claim 10-13 の値は旧値。原稿は修正済み。**

### B. THUNDER 誤認修正
THUNDER は Tucker 分解ではなく 2 段階 NMF（Brunet 法 + 特徴量選択、thundeR v0.0.6）。100kb で動作（10Mb ではない）。引用も Rowland et al. 2022 PLoS Genet に修正。

### C. RIPHAMMER restarts 修正
原稿が「10 random restarts」と記述していたが、実際は single run (seed=42)。修正済み。

---

## Summary (initial verification, pre-audit)

**注意**: 以下は監査前の初回検証結果。scHi-C 数値と THUNDER 関連は古い。

- **26 claims** checked from the claim-evidence correspondence table
- **Additional checks** performed for cross-section consistency, duplicate references, and qualitative claims
- **18 MATCH** (numbers correct within standard rounding)
- **6 MISMATCH** (numbers differ from data beyond rounding tolerance)
- **3 ROUNDING_OK** (rounding direction is non-standard but within 0.01)
- **1 UNVERIFIED** (pure separation for RIPHAMMER/StdNMF/PCA: hardcoded in script, not independently derivable from saved outputs)

---

## Claim-by-Claim Verification

### Claim 1: RIPHAMMER MAE=0.022, mean r=0.999

| Item | Detail |
|---|---|
| Section | Results §2, Abstract, Discussion |
| Data source | `output/simulation_100000/comparison_results_final.npz` |
| Actual MAE | 0.02175 |
| Actual mean r | 0.9991 (per-cell-type Pearson across 6 scenarios, via scipy.stats.pearsonr) |
| Verdict | **MATCH** (0.02175 → 0.022 at 3dp; 0.9991 → 0.999 at 3dp) |

### Claim 2: THUNDER MAE=0.043, r=0.995

| Item | Detail |
|---|---|
| Section | Results §2 |
| Data source | Same npz → `pred_thunder` |
| Actual MAE | 0.04286 |
| Actual mean r | 0.9952 |
| Verdict | **MATCH** (0.04286 → 0.043; 0.9952 → 0.995) |

### Claim 3: Standard NMF MAE=0.011, r=1.000, pure sep=2/4

| Item | Detail |
|---|---|
| Section | Results §2 |
| Data source | Same npz → `pred_stdnmf` |
| Actual MAE | 0.01111 |
| Actual mean r | 0.9999 |
| Manuscript r | 1.000 |
| Verdict (MAE, r) | **MATCH** (0.01111 → 0.011; 0.9999 → 1.000 at 3dp) |
| Pure separation | Hardcoded as "2/4" in `src/plot_method_comparison_4way.py` line 61; cannot independently verify from saved npz (which contains only 6 mixture scenarios, no pure samples). See Claim 5. |

### Claim 4: PCA MAE=0.193, r=0.621

| Item | Detail |
|---|---|
| Section | Results §2 |
| Data source | Same npz → `pred_pca` |
| Actual MAE | 0.19311 |
| Actual mean r | 0.621 (computed over 3 valid cell types; cell type 3 has zero variance in PCA predictions → NaN excluded, consistent with script logic) |
| Verdict | **MATCH** |

### Claim 5: Pure separation: RIPHAMMER 4/4, THUNDER 4/4, Std NMF 2/4, PCA 3/4

| Item | Detail |
|---|---|
| Section | Results §2 |
| Data source | `src/plot_method_comparison_4way.py` line 61 (hardcoded dict) |
| THUNDER verification | **Independently confirmed**: `thunder_H_fullgenome.tsv` pure block (rows 0–3) shows 4 unique dominant components (1, 0, 2, 3). THUNDER 4/4 = **MATCH** |
| RIPHAMMER, StdNMF, PCA | **UNVERIFIED**: The saved npz files contain only 6 mixture-scenario predictions. The full H matrices for these methods are not saved. Pure separation values are hardcoded in the plotting script from prior computation and cannot be independently re-derived without rerunning NMF. |

### Claim 6: TAD F1: RIPHAMMER 0.79, THUNDER 0.83, Std NMF 0.73

| Item | Detail |
|---|---|
| Section | Results §3 |
| Data source | `output/simulation_100000/tad_comparison.npz` |
| Actual | RIPHAMMER 0.7929, THUNDER 0.8316, Standard NMF 0.7335 |
| Verdict | **MATCH** (all round correctly to 2dp) |

### Claim 7: TAD Precision: RIPHAMMER 0.89, THUNDER 0.84, Std NMF 0.75

| Item | Detail |
|---|---|
| Section | Results §3 |
| Data source | Same npz |
| Actual | RIPHAMMER 0.8924, THUNDER 0.8378, Standard NMF 0.7496 |
| Verdict | **MATCH** |

### Claim 8: TAD Recall: RIPHAMMER 0.72, THUNDER 0.84, Std NMF 0.73

| Item | Detail |
|---|---|
| Section | Results §3 |
| Data source | Same npz |
| Actual | RIPHAMMER 0.7159, THUNDER 0.8370, Standard NMF 0.7261 |
| Verdict | **MATCH** (0.7159 → 0.72; 0.8370 → 0.84; 0.7261 → 0.73) |

### Claim 9: Insulation r median: RIPHAMMER 0.95, THUNDER 0.90, Std NMF 0.86

| Item | Detail |
|---|---|
| Section | Results §3 |
| Data source | Same npz → `{method}_insul_corr` |
| Actual medians | RIPHAMMER 0.9533, THUNDER 0.9024, Standard NMF 0.8622 |
| Verdict | **MATCH** |

### Claim 10: GAGE-seq MAE=0.136, mean r=0.74

| Item | Detail |
|---|---|
| Section | Results §4, Abstract |
| Data source | `data/scHiC/gage_seq/evaluation/evaluation.tsv` |
| Actual MAE | 0.13602 |
| Actual mean r | 0.73481 |
| MAE verdict | **MATCH** (0.13602 → 0.136) |
| Mean r verdict | **MISMATCH**: 0.73481 rounds to **0.73** at 2dp (standard rounding), not 0.74. The manuscript rounds up. |

### Claim 11: GAGE-seq per-type: excitatory r=0.73, inhibitory r=0.59, oligo r=0.88

| Item | Detail |
|---|---|
| Section | Results §4 |
| Data source | Same evaluation.tsv |
| Actual | excitatory 0.7295, inhibitory 0.5936, oligodendrocyte 0.8814 |
| Verdict | **MATCH** (all round correctly to 2dp) |

### Claim 12: Droplet Hi-C K=20: MAE=0.034, mean r=0.42

| Item | Detail |
|---|---|
| Section | Results §4 |
| Data source | `data/scHiC/droplet_hic/evaluation/evaluation.tsv` |
| Actual MAE | 0.03425 |
| Actual mean r | 0.41499 |
| MAE verdict | **MATCH** (0.03425 → 0.034) |
| Mean r verdict | **ROUNDING_OK**: 0.41499 rounds to 0.41 at 2dp (standard), manuscript says 0.42. Difference is 0.005. Non-standard rounding direction. |

### Claim 13: Droplet Hi-C merged K=5: MAE=0.117, mean r=0.52

| Item | Detail |
|---|---|
| Section | Results §4, Abstract |
| Data source | `data/scHiC/droplet_hic_merged/evaluation/evaluation.tsv` |
| Actual MAE | 0.11739 |
| Actual mean r | 0.51520 |
| Verdict | **MATCH** (0.11739 → 0.117; 0.51520 → 0.52) |

### Claim 14: mTEC comp0 loading 0.82

| Item | Detail |
|---|---|
| Section | Results §5 |
| Data source | `output/nmf_100000/H_nmf_k8.tsv` col 11 (mTEC_WT) |
| Actual | 0.8205 |
| Verdict | **MATCH** (0.8205 → 0.82) |

### Claim 15: Brain comp5 loadings 0.86–0.92

| Item | Detail |
|---|---|
| Section | Results §5 |
| Data source | Same H matrix, cols 12–14 (Bonev_ES, Bonev_NPC, Bonev_CN) |
| Actual | Bonev_ES 0.8554, Bonev_NPC 0.9242, Bonev_CN 0.9140 |
| Range | 0.8554–0.9242 |
| Verdict | **MATCH** (0.8554 → 0.86; 0.9242 → 0.92; range description correct) |

### Claim 16: CD4_SP comp2 loading 0.93

| Item | Detail |
|---|---|
| Section | Results §5 |
| Data source | Same H matrix, col 0 (CD4_SP_thymocyte) |
| Actual | 0.9323 |
| Verdict | **MATCH** (0.9323 → 0.93) |

### Claim 17: DN comp6 loading 0.84

| Item | Detail |
|---|---|
| Section | Results §5 |
| Data source | Same H matrix, col 2 (DN_thymocyte) |
| Actual | 0.8423 |
| Verdict | **MATCH** (0.8423 → 0.84) |

### Claim 18: Treg trajectory: comp7 0.94, comp4 0.95, comp1 0.94

| Item | Detail |
|---|---|
| Section | Results §5 |
| Data source | Same H matrix |
| Actual | Treg_precursor (comp 7) = **0.9451**, Foxp3low (comp 4) = 0.9533, Foxp3neg (comp 1) = 0.9390 |
| Verdict | **MISMATCH** for Treg_precursor: 0.9451 rounds to **0.95** at 2dp, not 0.94 as stated. The other two are correct (0.9533 → 0.95; 0.9390 → 0.94). |
| Correct text | "loadings **0.95**, 0.95, and 0.94" |

### Claim 19: N=1,232,364 features

| Item | Detail |
|---|---|
| Section | Methods |
| Data source | `output/simulation_100000/X_bulk.npy` shape |
| Actual | shape = (1232364, 10) |
| Verdict | **MATCH** |

### Claim 20: 27,000 bins at 100kb

| Item | Detail |
|---|---|
| Section | Background, Methods |
| Verification | mm10 autosome sizes (UCSC), computed as `ceil(chr_size / 100000)` per chromosome then summed |
| Actual | Total autosome bp = 2,462,745,373; total bins = **24,639** |
| Manuscript | "approximately 27,000 bins" |
| Verdict | **MISMATCH**: 24,639 is approximately **25,000**, not 27,000. The manuscript overstates by ~10% (2,361 bins). The claim also appears in Background ("approximately 27,000 bins") and Discussion ("27,000 × 27,000 × M tensor"). |
| Correct text | "approximately **25,000** bins" and "27,000² ≈ 7.3 × 10⁸" should be "25,000² ≈ 6.3 × 10⁸" |

### Claim 21: True fractions match stated values

| Item | Detail |
|---|---|
| Section | Methods |
| Data source | `comparison_results_final.npz` → `true_frac` |
| Actual | equal [0.25,0.25,0.25,0.25], CD4_dom [0.70,0.10,0.10,0.10], CD4DN_dom [0.40,0.40,0.10,0.10], Treg_rare [0.35,0.30,0.30,0.05], gradient [0.10,0.20,0.30,0.40], extreme [0.85,0.05,0.05,0.05] |
| Verdict | **MATCH** (all 6 scenarios match exactly) |

### Claim 22: GAGE-seq 9,047 cells

| Item | Detail |
|---|---|
| Section | Results §4 |
| Data source | `data/scHiC/gage_seq/metadata/cell_annotations.tsv` |
| Actual | 9,048 lines (9,047 data rows + 1 header) |
| Verdict | **MATCH** |

### Claim 23: Droplet Hi-C 6,211 cells

| Item | Detail |
|---|---|
| Section | Results §4 |
| Data source | `data/scHiC/droplet_hic/metadata/cell_annotations.tsv` |
| Actual | 6,212 lines (6,211 data rows + 1 header) |
| Verdict | **MATCH** |

### Claim 24: Merged categories: Excitatory 9, Inhibitory 6, Astrocyte 1, Oligo 2, Other_glia 2

| Item | Detail |
|---|---|
| Section | Results §4, Methods |
| Data source | `data/scHiC/droplet_hic_merged/merge_map.json` |
| Actual | Excitatory: 9, Inhibitory: 6, Astrocyte: 1, Oligo: 2, Other_glia: 2 |
| Verdict | **MATCH** |

### Claim 25: 15 samples in mTEC analysis

| Item | Detail |
|---|---|
| Section | Results §5, Methods |
| Data source | `output/nmf_100000/cells.tsv` and `H_nmf_k8.tsv` shape |
| Actual | 15 samples (11 thymocyte + 1 mTEC + 3 brain); H matrix shape (8, 15) |
| Verdict | **MATCH** |

### Claim 26: RIPHAMMER per-scenario MAE range 0.005–0.044

| Item | Detail |
|---|---|
| Section | Results §2 |
| Data source | Computed from `comparison_results_final.npz` |
| Actual per-scenario MAE | equal: 0.025, CD4_dom: 0.021, CD4DN_dom: 0.020, Treg_rare: 0.024, gradient: 0.022, extreme: 0.018 |
| Actual range | **0.018–0.025** |
| Individual error range | 0.0005–0.039 (per cell-type per scenario, not per-scenario MAE) |
| Verdict | **MISMATCH**: Neither interpretation matches 0.005–0.044. The per-scenario MAE range is 0.018–0.025 (much narrower than stated). The individual absolute error range is 0.001–0.039 (different bounds than stated). |
| Correct text | "range **0.018–0.025**" (if reporting per-scenario MAE) |

---

## Additional Checks

### A. Abstract vs Results consistency

All numbers in the Abstract appear in the Results section and are consistent:
- MAE 0.022 ✓
- F1 0.79 ✓
- median r 0.95 ✓
- 0.74 for K=3 ✓ (though both are rounded up from 0.735)
- 0.52 for K=5 ✓

**Verdict**: CONSISTENT (both sections use the same rounded values)

### B. Discussion vs Results consistency

All numerical claims in the Discussion match Results:
- Std NMF MAE 0.011 vs RIPHAMMER 0.022 ✓
- Insulation r 0.86 vs 0.95 ✓
- THUNDER F1 0.83 vs RIPHAMMER 0.79 ✓
- Simulation r 0.999 → GAGE-seq 0.74 → Droplet merged 0.52 → Droplet K=20 0.42 ✓

**Verdict**: CONSISTENT

### C. DP and mature Treg shared component loadings

| Item | Detail |
|---|---|
| Manuscript | "DP and mature Treg samples shared a component (component 3, loadings 0.44–0.54)" |
| Actual | DP: 0.5408, Mature_Treg_GFP: 0.4343, Mature_Treg_Thy1.1: 0.4762 |
| Actual range | 0.43–0.54 |
| Verdict | **MISMATCH**: Lower bound is 0.43 (Mature_Treg_GFP), not 0.44. Should be "loadings **0.43**–0.54". |

### D. "RIPHAMMER's errors were distributed evenly across scenarios"

| Item | Detail |
|---|---|
| Manuscript | "RIPHAMMER's errors were distributed evenly across scenarios (range 0.005–0.044)" |
| Actual per-scenario MAE | Range 0.018–0.025 (ratio of max/min = 1.37) |
| Verdict | The qualitative claim that errors are "evenly distributed" is **SUPPORTED** (the ratio is quite narrow). However, the numeric range (0.005–0.044) is **WRONG** as noted in Claim 26. |

### E. Standard NMF "over 0.02 in others"

| Item | Detail |
|---|---|
| Manuscript (Results §2) | "standard NMF achieved near-zero error in some scenarios but over 0.02 in others" |
| Actual StdNMF per-scenario MAE | equal: 0.008, CD4_dom: 0.015, CD4DN_dom: 0.009, Treg_rare: 0.009, gradient: 0.008, extreme: 0.017 |
| Maximum StdNMF scenario MAE | 0.017 (extreme scenario) |
| Verdict | **MISMATCH**: The maximum per-scenario MAE for StdNMF is 0.017, which is **not** over 0.02. Should say "over **0.015** in others" or simply remove the specific threshold. |

### F. Duplicate references

| Item | Detail |
|---|---|
| Reference [4] | Bonev B, Mendelson Cohen N, Szabo Q, et al. Multiscale 3D genome rewiring during mouse neural development. Cell. 2017;171:557–572. |
| Reference [16] | Bonev B, Mendelson Cohen N, Szabo Q, et al. Multiscale 3D genome rewiring during mouse neural development. Cell. 2017;171:557–572. |
| Verdict | **MISMATCH (DUPLICATE REFERENCE)**: [4] and [16] are the same paper. One should be removed and all citations updated. [4] is cited in Background (TAD boundary shifts), [16] is cited in Methods (brain Hi-C source). Both should use a single reference number. |

### G. GAGE-seq mean r rounding direction

| Item | Detail |
|---|---|
| Actual | 0.73481 |
| Standard rounding to 2dp | 0.73 |
| Manuscript | 0.74 |
| Verdict | **ROUNDING_OK** (non-standard rounding up, difference = 0.005; appears in both Results and Abstract consistently) |

### H. Droplet Hi-C K=20 mean r rounding direction

| Item | Detail |
|---|---|
| Actual | 0.41499 |
| Standard rounding to 2dp | 0.41 |
| Manuscript | 0.42 |
| Verdict | **ROUNDING_OK** (non-standard rounding up, difference = 0.005; appears in both Results and Discussion consistently) |

### I. Discussion claim: "0.999 (simulation) to 0.74 (GAGE-seq, K=3)"

Both values are consistent with Results. The drop from 0.999 to 0.74 is correctly described. However, as noted, 0.74 is a rounded-up value from actual 0.735.

**Verdict**: ROUNDING_OK (consistent with Results but actual value is 0.735)

---

## Summary of Issues Requiring Correction

### Critical Mismatches (6)

1. **Claim 20 (bin count)**: "approximately 27,000 bins" should be "approximately **25,000** bins". Affects Background, Methods, and the 7.3 × 10⁸ calculation.

2. **Claim 26 (per-scenario MAE range)**: "range 0.005–0.044" should be "range **0.018–0.025**". Affects Results §2.

3. **Claim 18 (Treg_precursor loading)**: "loadings 0.94, 0.95, and 0.94" should be "loadings **0.95**, 0.95, and 0.94". Affects Results §5.

4. **Additional Check C (DP/Treg range)**: "loadings 0.44–0.54" should be "loadings **0.43**–0.54". Affects Results §5.

5. **Additional Check E (StdNMF threshold)**: "over 0.02 in others" should be "over **0.015** in others" or similar. Affects Results §2.

6. **Additional Check F (duplicate reference)**: References [4] and [16] are identical (Bonev et al. 2017). Merge into one reference.

### Non-Standard Rounding (3)

7. **Claim 10 (GAGE-seq mean r)**: Actual 0.735 reported as 0.74 (rounds to 0.73 by standard rules). Affects Results §4, Abstract, Discussion.

8. **Claim 12 (Droplet K=20 mean r)**: Actual 0.415 reported as 0.42 (rounds to 0.41 by standard rules). Affects Results §4.

9. **Additional Check I (Discussion)**: Same GAGE-seq 0.74 and Droplet 0.42 rounding issues propagate to Discussion.

### Unverified (1)

10. **Claim 5 (pure separation for RIPHAMMER, StdNMF, PCA)**: Values are hardcoded in the plotting script. THUNDER 4/4 is independently verified. The others cannot be re-derived from saved output files without rerunning the NMF decomposition.

---

## Locations in Manuscript Requiring Edits

| Line/Para | Current text | Correction |
|---|---|---|
| Background ¶4 | "approximately 27,000 bins" | "approximately **25,000** bins" |
| Background ¶4 | "27,000² ≈ 7.3 × 10⁸" | "25,000² ≈ 6.3 × 10⁸" |
| Results §1 ¶1 | "approximately 27,000 bins" | "approximately **25,000** bins" |
| Results §2 ¶3 | "range 0.005–0.044" | "range **0.018–0.025**" |
| Results §2 ¶3 | "over 0.02 in others" | "over **0.015** in others" |
| Results §5 ¶2 | "loadings 0.94, 0.95, and 0.94" | "loadings **0.95**, 0.95, and 0.94" |
| Results §5 ¶2 | "loadings 0.44–0.54" | "loadings **0.43**–0.54" |
| Methods: THUNDER | "approximately 27,000 bins" | "approximately **25,000** bins" |
| References | [4] and [16] are duplicates | Merge into one reference; update all citation numbers |
| (Optional) Results §4 / Abstract | "mean Pearson correlation of 0.74" | Consider changing to **0.73** (standard rounding of 0.735) |
| (Optional) Results §4 | "mean r = 0.42" | Consider changing to **0.41** (standard rounding of 0.415) |
