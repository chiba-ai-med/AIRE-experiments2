# Cold Reader Review: RIPHAMMER Manuscript

Reviewer profile: Bioinformatics researcher familiar with genomics, gene regulation, and computational biology. No prior experience with Hi-C deconvolution specifically. First encounter with this research.

---

## 1. Title + Abstract

### What I understood

The paper presents a new method called RIPHAMMER for decomposing bulk Hi-C data (which measures genome-wide chromatin interactions) into cell-type-specific contributions. The key innovation is representing Hi-C data not as a full contact matrix but as feature vectors grouped by genomic distance, then applying NMF with shared coefficients across distance bands. The distance-band normalization preserves scale-specific contact patterns better than standard NMF or THUNDER's feature-selection approach.

The abstract claims three validation tiers: (1) simulations showing MAE of 0.022 and TAD recovery F1 of 0.79, (2) single-cell Hi-C pseudo-bulk with correlations of 0.98 (K=3) and 0.76 (K=5), and (3) a real application to mTEC/thymocyte Hi-C revealing a cell-type-specific domain at the *Aire* locus.

### Main question and main finding

**Main question**: Can we deconvolve bulk Hi-C at sub-megabase resolution to recover both cell-type proportions and cell-type-specific chromatin structures (especially TADs)?

**Main finding**: Yes -- the distance-band NMF formulation makes this tractable at 100 kb, and it works well enough to find biologically meaningful structure at the *Aire* locus.

### What I expect the paper to show

- A clear algorithmic description of the multi-band NMF
- Simulation benchmarks showing improvement over THUNDER (at comparable resolution) and standard NMF
- Validation on real (scHi-C) data with known proportions
- A biological application to mTEC showing something novel about *Aire*

### Questions that arose

- "distance-band non-negative matrix factorization" -- I understand NMF and I roughly understand the concept, but I want to see a figure explaining the distance-band grouping. How many bands? How are they defined?
- "mean absolute error of 0.022" -- This sounds excellent, but how does it compare to the difficulty of the problem? Is 0.022 out of 1.0?
- "mean Pearson correlation of 0.98 for three cell types and 0.76 for five" -- Still a drop from simulations (0.999), but much more convincing than I'd expect for real data. Is this expected?
- "eight components corresponding to distinct cell types" -- How was K=8 chosen? Is this a parameter the user sets?
- The acronym RIPHAMMER is never expanded. Is it an acronym? Or just a name?

### Eagerness to continue

**Eager.** The abstract is well-structured and lays out a clear narrative arc. The claimed algorithmic advantage over THUNDER (better structural preservation at the same resolution) is intriguing and makes me want to see how the math works. The *Aire* locus application adds biological depth beyond a pure methods paper.

---

## 2. Background (paragraph by paragraph)

### Paragraph 1: Chromatin hierarchy and Hi-C

Standard introduction establishing that chromatin has 3D structure at multiple scales (compartments, TADs, loops) and Hi-C measures it. Notes that bulk Hi-C gives population averages. Clear and well-cited.

**Understood**: The problem setup -- bulk Hi-C is a superposition of cell-type-specific structures.

### Paragraph 2: Why averaging matters

Explains that TAD boundaries shift between cell types, cell-type-specific loops exist, and bulk data cannot distinguish shared versus cell-type-specific contacts. Good motivation.

**Understood**: The biological stakes of deconvolution -- not just proportions, but structural features.

**Question**: "contacts present in all cells or only in a subset" -- this is a nice framing. I assume the deconvolution separates these, but how does the method handle contacts that are truly shared across all cell types?

### Paragraph 3: scHi-C limitations

Notes that scHi-C is sparse and not available for most tissues. Brief and appropriate.

**Understood**: Why computational deconvolution is needed even though scHi-C exists.

### Paragraph 4: THUNDER and the resolution bottleneck

Explains that THUNDER uses a two-step NMF approach (Brunet method with feature selection, thundeR R package) on the same feature-vector representation. Both methods operate at 100 kb resolution. The mouse genome has ~25,000 bins at this resolution. The key difference is that THUNDER applies feature selection without distance-aware normalization, while RIPHAMMER's per-band L1 normalization preserves the relative scale of contacts at each genomic distance.

**Understood**: The algorithmic distinction between the two methods. Both can run at 100 kb, so the comparison is fair -- the advantage is in how distance-dependent contact patterns are handled, not in raw resolution.

**Question**: Is THUNDER the only prior method for Hi-C deconvolution, or are there others?

### Paragraph 5: The key insight

This is the conceptual heart of the paper. Instead of a contact matrix, represent Hi-C as feature vectors (rows = locus pairs, columns = samples). Group features by genomic distance into "bands." Apply NMF with per-band basis matrices (W_d) and a single shared coefficient matrix (H). The shared H enforces consistent proportions across distance scales; per-band W allows scale-specific contact patterns.

**Understood**: The core algorithmic idea. The distance-band grouping is elegant -- it exploits the fact that short-range contacts (TADs) and long-range contacts (compartments) carry different biological signals, so each distance scale should have its own basis vectors. The shared H is the key constraint that ties it all together as a deconvolution.

**Questions**:
- "scales linearly with the number of non-zero contacts" -- I'd like to see this claim justified more formally. The number of W_d matrices is the number of distance bands, so there's a multiplicative factor there. Is it truly linear?
- How are the distance bands defined? By exact genomic distance (each unique distance = one band)? Or are distances grouped into broader windows?

### Paragraph 6: Validation preview

Lists three validation settings: simulations, scHi-C pseudo-bulk, and mTEC/thymocyte application. Mentions that the mTEC system is one "in which cell-type-specific chromatin organization at the *Aire* locus is expected but has not been directly resolved by deconvolution."

**Understood**: The validation strategy. Nice that they acknowledge the expectation at *Aire* upfront -- this is hypothesis-driven, not purely exploratory.

### What I expect the first experiment/result to demonstrate

Before seeing results: I expect the first result to be either (a) a schematic figure showing how the method works, or (b) the simulation benchmark. Given the abstract's ordering, I expect a method overview figure first, then the proportion recovery simulation.

### Overall Background assessment

Well-written and clearly motivated. The algorithmic distinction between THUNDER's feature-selection approach and RIPHAMMER's distance-band normalization is clear. I did not feel I was missing prerequisites. The only thing I noticed is that THUNDER is the only competing method mentioned -- is the field really that small, or are there other approaches (e.g., reference-based deconvolution adapted from RNA-seq)?

**Eagerness**: Still eager. The key insight paragraph made the method click conceptually. I want to see the formalization and results.

---

## 3. Results: Algorithm Overview (RIPHAMMER decomposes Hi-C by genomic distance bands)

### What I understood

This is a concise restatement of the method with specific notation: X is N x M (locus pairs x samples), partitioned into bands by genomic distance. For each band d: X_d ≈ W_d H, where H is shared. After convergence, W_d columns describe per-component contact patterns at distance d, and H columns give per-sample mixing proportions.

The scaling argument: at 100 kb, the mouse genome has ~25,000 bins, but non-zero locus pairs number hundreds of thousands to a few million -- far fewer than the 25,000^2 ≈ 6.3 x 10^8 entries of the full matrix.

### Questions

- "features are partitioned into distance bands -- groups of locus pairs whose interacting loci are separated by similar genomic distances" -- This says "similar" distances, which is vaguer than the Methods will presumably be. How many bands? Is each unique bin-pair distance its own band, or are distances grouped?
- I notice there's no mention of how K (number of components) is chosen. This seems like it could be a major practical issue.
- Fig. 1 is referenced but not shown (this is a manuscript draft). I assume it shows the schematic: contact matrix -> feature vectors -> distance-band grouping -> NMF -> reconstructed maps.

### What mechanism or comparison did I understand from the Fig. 1 reference?

From the description alone (without seeing the figure): I understand that Fig. 1 is a method schematic showing the input (feature matrix with distance labels), the partitioning into bands, the shared NMF across bands, and the output (W matrices per band + shared H). The comparison implied is contact-matrix representation (THUNDER-style) versus feature-vector representation (RIPHAMMER-style).

### Eagerness

Still engaged. The section is short and appropriate for an algorithm overview. I want numbers now.

---

## 4. Results: Simulation Proportion Recovery

### What I understood

**Setup**: Simulated bulk Hi-C at 100 kb from four mouse thymocyte types (CD4_SP, DN, DP, Treg). Ten samples: 4 pure + 6 mixtures with varying profiles (equal, dominant, skewed, etc.).

**Methods compared**: RIPHAMMER, THUNDER (at the same 100 kb resolution), standard NMF (same features, no distance-band grouping), PCA (baseline).

**Key results**:
| Method | MAE | Mean r | Pure separation |
|--------|-----|--------|-----------------|
| RIPHAMMER | 0.022 | 0.999 | 4/4 |
| THUNDER | 0.043 | not given | 4/4 |
| Standard NMF | 0.011 | not given | 2/4 |
| PCA | 0.193 | 0.621 | not given |

Standard NMF achieves the lowest MAE but conflates 2 of 4 cell types (only 2/4 pure separation). RIPHAMMER has slightly higher MAE but separates all four. THUNDER works at the same resolution with comparable proportion accuracy.

### What was confirmed?

- RIPHAMMER can recover proportions accurately (MAE 0.022).
- The distance-band grouping matters: standard NMF on the same features fails to separate all cell types, even though its overall MAE is lower. This is an important nuance -- aggregate error metrics can be misleading if the method conflates cell types.
- THUNDER works at the same resolution with reasonable accuracy (MAE 0.043).

### What remains uncertain?

- **Standard NMF's lower MAE is puzzling**: If it conflates 2 of 4 cell types, how can it have a lower MAE? Presumably it gets the conflated pair "right on average" in mixtures while mislabeling pure samples. The text says "achieved near-zero error in some scenarios but over 0.015 in others." I want to understand this better.
- **THUNDER's correlation is not given**: Only MAE. Would be nice to have all metrics for all methods for comparison.
- **Sample size**: Only 10 samples (4 pure + 6 mix). Is this realistic? The scHi-C validation later uses 20 samples, which is still small. In practice, how many bulk Hi-C samples does a lab have?

### Confusion about numbers

The fact that standard NMF has the lowest MAE (0.011) but only 2/4 pure separation is initially confusing. The text does explain this, but it took me a moment. A reader skimming the abstract's "MAE of 0.022" might not realize this is not the best MAE in the comparison -- that nuance is only in the Results.

### Eagerness

Engaged. The simulation is clean and the pure-separation metric nicely catches a failure mode that MAE alone would miss. I want to see the TAD structure results next.

---

## 5. Results: TAD Structure Recovery

### What I understood

This section asks: do the deconvolved contact maps (reconstructed from W_d matrices) reproduce the TAD structure of the true cell-type-specific Hi-C?

Three evaluation aspects: TAD boundary detection (precision/recall/F1), insulation score correlation, and visual similarity.

**Key numbers**:
| Method | F1 | Insulation r (median) |
|--------|----|-----------------------|
| RIPHAMMER | 0.79 | 0.95 |
| THUNDER | 0.83 | 0.90 |
| Standard NMF | 0.73 | 0.86 |

RIPHAMMER has the best insulation score correlation (0.95), which the paper argues is the most informative continuous metric. THUNDER has a higher F1 (0.83 vs 0.79) at the same 100 kb resolution, but RIPHAMMER's insulation score advantage (0.95 vs 0.90) suggests better preservation of continuous structural features.

### What was confirmed?

- RIPHAMMER recovers TAD structure at 100 kb resolution with high fidelity (insulation r = 0.95).
- The distance-band formulation specifically helps preserve the balance of local vs. distal contacts, which is exactly what insulation scores measure. This is a nice mechanistic explanation.
- Standard NMF produces smoother, less structured maps.

### What remains uncertain?

- **THUNDER's higher F1 (0.83 vs 0.79)**: Since both methods run at the same 100 kb resolution, this is a fair head-to-head. The paper argues RIPHAMMER's advantage lies in insulation score correlation (0.95 vs 0.90), a continuous metric that better captures structural fidelity. I find this convincing but would like to see discussion of why THUNDER achieves higher boundary F1 -- is its feature selection particularly good at boundary-adjacent signals?
- **Precision/recall breakdown**: RIPHAMMER has precision 0.89, recall 0.72. So it misses ~28% of true boundaries but most of what it calls is correct. Is this recall good enough for biology? Hard to say without context.
- **Visual evidence**: The text describes Fig. 3 showing chromosome 10 contact maps. Without seeing the figure, I have to take the description on faith. Triangular TAD structures "closely matching" true maps is reassuring but qualitative.

### Eagerness

Still engaged. The insulation score argument is convincing, and the fair head-to-head with THUNDER at the same resolution is a strength. Moving on to scHi-C validation.

---

## 6. Results: scHi-C Validation

### What I understood

This is the independent validation -- mixtures constructed from scHi-C data rather than from the same data used for benchmarking.

Two datasets:
1. **GAGE-seq** (mouse brain cortex): 9,047 cells, 3 broad types. K=3, M=20 samples.
   - MAE = 0.057, mean r = 0.978. Per-type: all >0.94.
2. **Droplet Hi-C** (mouse brain cortex): 6,211 cells, 20 fine types.
   - K=20, M=20: MAE = 0.030, mean r = 0.724.
   - K=5 (merged), M=20: MAE = 0.083, mean r = 0.755.

### What was confirmed?

- RIPHAMMER works on real (non-simulated) data with known proportions.
- Performance degrades from simulations (r = 0.999 → 0.978 → 0.755), which is expected but the GAGE-seq result (r = 0.978) is impressively close to the simulation.
- All cell types in GAGE-seq show high correlations (>0.94) -- even the most challenging type performs well.
- K approaching M degrades performance because H becomes underdetermined, but K=20 still achieves r = 0.724.
- Merging fine types into broad categories improves correlation, confirming that distinctiveness matters.

### What remains uncertain?

- **MAE of 0.057 for K=3**: This is higher than the simulation MAE of 0.022 but quite reasonable for real data. The gap likely reflects biological noise and annotation uncertainty in scHi-C.
- **No comparison methods on scHi-C**: THUNDER and standard NMF are not evaluated on the scHi-C data. Why not? This would have been a valuable comparison -- especially now that THUNDER runs at the same resolution.
- **Practical guidance**: The paper says "users should ensure that the number of samples exceeds the number of expected cell types." The GAGE-seq case (M=20, K=3, r=0.978) validates this well, but how much margin is needed?
- **Dirichlet mixing**: Using α=1 gives uniform proportions over the simplex. In real tissue, proportions are rarely uniform -- some cell types dominate. Would results differ with skewed priors?

### Confusion about numbers

The K=20, M=20 scenario shows MAE of 0.030 and correlation of 0.724. The low MAE is partly because each type contributes little to any mixture, but the correlation of 0.724 for 20 cell types at K=M is actually respectable. The improvement here (from 0.42 in an earlier version) suggests the method is robust even in this challenging regime.

### Eagerness

Moderate. The validation is honest (they report the bad numbers too), which I appreciate. But the lack of comparison methods here is a gap. I'm now most interested in the mTEC application, which is where the biological story lives.

---

## 7. Results: mTEC Deconvolution

### What I understood

**Setup**: 15 bulk Hi-C samples: 11 thymocyte subtypes, 1 mTEC (wild type), 3 brain samples (outgroup). K=8, 100 kb resolution.

**Key findings**:
- mTEC dominates component 0 (loading 0.82) -- distinct from all thymocytes.
- Brain samples cluster into component 5 (loadings 0.86-0.92) -- correctly separated as unrelated tissue.
- CD4 SP -> component 2 (0.93); DN -> component 6 (0.84).
- Treg developmental trajectory across 3 components (7, 4, 1), suggesting progressive chromatin reorganization.
- DP and mature Treg share component 3 (0.44-0.54), consistent with their developmental proximity.

### What was confirmed?

- RIPHAMMER separates biologically distinct cell types (mTEC vs. thymocytes vs. brain).
- The brain outgroup works as an internal positive control.
- The developmental trajectory of Treg is reflected in chromatin component space.
- Results are biologically plausible even without ground truth.

### What remains uncertain?

- **K=8 selection**: How was K=8 chosen? The paper mentions Supplementary Fig. S4 for robustness analysis, but no criterion is given here. With 15 samples, K=8 means roughly 2 samples per component -- this feels tight.
- **DP and mature Treg sharing a component**: Is this genuine biology or insufficient resolution? The loadings of 0.44-0.54 suggest these two are genuinely mixed, which could be either co-occupancy in a chromatin state or failure to separate.
- **No replication**: One mTEC sample. How robust is the component assignment with a single sample?
- **Component numbering**: The components are numbered 0-7 but there's no inherent ordering. This is fine for experts but could confuse general readers.

### Eagerness

High. The biological results are compelling. The clean separation of brain, mTEC, and thymocyte subtypes is reassuring. I want to see the *Aire* locus now.

---

## 8. Results: Aire Locus

### What I understood

Zooming into chr10: 76.75-78.6 Mb at 10 kb resolution around the *Aire* gene. The mTEC component (component 0) shows:
1. A differential contact domain (~0.5 Mb) of enriched contacts centered on *Aire*, surrounded by depleted contacts -- suggesting a cell-type-specific sub-TAD.
2. An insulation score minimum ~100 kb upstream of *Aire* defining a boundary absent in thymocyte components.
3. The strongest contact intensity at the *Aire* locus among all eight components.

The interpretation: *Aire* expression in mTECs is accompanied by local chromatin reorganization creating a permissive domain. This could not have been seen in undeconvolved bulk data.

### What was confirmed?

- The mTEC-specific chromatin domain at *Aire* is a novel finding (or at least newly demonstrated via deconvolution).
- The finding is consistent with prior evidence that *Aire* requires a permissive chromatin environment (reference [12]).
- The deconvolution adds value: this structure is invisible in the bulk average.

### What remains uncertain?

- **Causality**: The paper is careful to say "accompanied by -- and may require" but I'm still unclear on the direction. Does the chromatin domain enable *Aire* expression, or does *Aire* expression create the domain? This is a limitation of the approach (observational).
- **Single sample**: Again, this is based on one mTEC sample. How confident can we be that this is a robust feature rather than noise in one sample?
- **10 kb resolution**: The main analysis was at 100 kb. The *Aire* locus is examined at 10 kb. Were all 15 samples reprocessed at 10 kb for this region, or just the RIPHAMMER W matrices from the 100 kb run? The Methods clarify this ("the same samples were also processed at 10-kilobase resolution over the region"), which answers my question -- but I had to jump to Methods to confirm.
- **Statistical significance**: No formal test of whether the differential contacts or insulation differences are statistically significant. The description is entirely descriptive/visual.

### Eagerness

The *Aire* finding is a nice endpoint for the paper -- it demonstrates biological utility. But the lack of statistical testing or replication leaves me wanting more. This is a "see, it works in a biologically plausible way" rather than a rigorous validation.

---

## 9. Discussion + Limitations + Future

### What I understood

**Discussion main points**:
1. RIPHAMMER's distance-band L1 normalization better preserves structural fidelity than THUNDER's feature-selection approach, at the same 100 kb resolution.
2. Standard NMF comparison shows why distance-band grouping matters: it prevents mixing short-range and long-range signals across cell types, which is why insulation scores are faithfully preserved.
3. THUNDER's higher TAD F1 (0.83 vs 0.79) reflects that feature selection can be effective for boundary detection, but RIPHAMMER's insulation score advantage (0.95 vs 0.90) captures continuous structural fidelity better.
4. The drop from simulation (r=0.999) to real data (r=0.978, 0.755) reflects genuine challenges: annotation noise, cell variability, and the K-to-M ratio, though the GAGE-seq result is very strong.
5. The mTEC application shows biological discovery is possible.

**Limitations** (four):
1. Linearity assumption -- valid for counts but not for normalized measures.
2. K must be set a priori -- heuristic available but no automatic method.
3. scHi-C validation limited to mouse brain cortex only.
4. No ground truth for the mTEC application.

**Future directions**:
- Higher resolution (25 kb, 10 kb) for loops and regulatory contacts.
- Integration with single-cell multiome data for reference-based deconvolution.
- Extension to other assays (Micro-C, SPRITE, GAM).

### Take-home messages

1. Distance-band NMF is a scalable formulation that makes sub-megabase Hi-C deconvolution tractable.
2. The shared H / per-band W constraint is what preserves structural fidelity (TADs), even at a slight cost to proportion accuracy.
3. RIPHAMMER works well enough on real data to find biologically meaningful cell-type-specific chromatin structures.

### What was left unresolved?

- How to choose K in practice.
- Whether the method generalizes beyond mouse thymocyte and brain systems.
- Whether the *Aire* finding replicates in independent mTEC samples.
- How performance scales with the number of samples (the M >> K requirement is stated but not characterized).
- No comparison with reference-based deconvolution (e.g., CIBERSORTx for RNA-seq) -- could a similar reference-based approach work for Hi-C?
- The computational cost is never mentioned. How long does RIPHAMMER take? How much memory?

### Eagerness

The Discussion is balanced and honest. The limitations section covers the main weaknesses I noted. The future directions are reasonable. I didn't feel anything was swept under the rug, though computational performance details are absent.

---

## 10. Methods

### Multi-band NMF formulation

Clear mathematical presentation. Each unique distance value delta forms its own band -- so the number of bands equals the number of unique bin-pair distances. For 100 kb resolution across a chromosome, this could be hundreds of bands. The objective function is a sum of squared Frobenius norms across bands, with an optional L2 penalty on W (set to 0 in all experiments). Columns of H are constrained to sum to 1.

Multiplicative update rules are provided. Initialization is uniform random with 500 iterations.

**Key detail I was looking for**: "Before optimization, each band's features are L1-column-normalized so that the total signal per sample is equal within each band, preventing high-contact bands from dominating the objective." This is important -- without it, short-distance (high-contact) bands would dominate.

**Questions**:
- With lambda = 0 in all experiments, why include it in the formulation?
- 500 iterations -- is this sufficient? Any convergence check?
- Uniform random initialization with a single run (seed=42) -- was this sufficient? NMF is known to have local minima. THUNDER uses 10 restarts; why doesn't RIPHAMMER?

### Simulation data

1,232,364 features from 4 cell types, 10 samples (4 pure + 6 mix). Poisson noise added. Clear and reproducible.

### THUNDER comparison

THUNDER (thundeR R package v0.0.6, Rowland et al. 2022) ran at the same 100 kb resolution as RIPHAMMER, using rank 4 and 10 restarts. This is a controlled head-to-head comparison -- a strength of the paper.

### Standard NMF and PCA baselines

Standard NMF with NNDSVD initialization (note: RIPHAMMER uses random initialization -- is this a confound?). PCA loadings projected onto the non-negative simplex. Straightforward.

### scHi-C pseudo-bulk protocol

GAGE-seq and Droplet Hi-C preprocessing described. Pseudo-bulk generation by cell-type aggregation, median-normalization before mixing. 20 samples from Dirichlet(alpha=1). Hungarian algorithm for component assignment.

### mTEC and thymocyte Hi-C

11 thymocyte + 1 mTEC + 3 brain = 15 samples. mTEC processed through nf-core/hic pipeline. *Aire* locus at 10 kb with 50 kb insulation window.

### Evaluation metrics

Well-defined: MAE, per-cell-type Pearson correlation, pure separation, TAD boundary detection (insulation-based, tolerance ± 2 bins = 200 kb), Hungarian assignment.

**Question**: The TAD boundary tolerance of ±2 bins (200 kb at 100 kb resolution) seems generous. Since both RIPHAMMER and THUNDER run at the same resolution, the tolerance is at least consistent across methods.

### Overall Methods assessment

Well-written and sufficiently detailed for reproduction. The main gap is computational performance: no mention of runtime, memory usage, or scalability benchmarks. For a method paper claiming scalability advantages, this is a notable omission.

---

## Final Summary

### What is this paper about and what did it find?

RIPHAMMER is a method for deconvolving bulk Hi-C data into cell-type-specific chromatin contact patterns. The key innovation is representing Hi-C contacts as feature vectors grouped by genomic distance ("distance bands") and applying NMF with per-band L1 normalization and a single shared coefficient matrix. This preserves scale-specific contact patterns better than THUNDER's feature-selection approach or standard NMF, as demonstrated by superior insulation score correlation at the same 100 kb resolution.

The paper validates the method in three settings: (1) simulations showing accurate proportion recovery (MAE = 0.022) and TAD structure preservation (insulation r = 0.95); (2) single-cell Hi-C pseudo-bulk mixtures showing strong real-data performance (r = 0.978 for K=3, r = 0.755 for K=5); and (3) a biological application to mouse thymic epithelial cells revealing a cell-type-specific chromatin domain at the *Aire* locus that is invisible in bulk data.

### Unresolved questions

1. **How to choose K**: No automatic method is provided; the heuristic (reconstruction error + pure separation) requires knowing the true K.
2. **Scalability details**: Runtime and memory are never reported. For a scalability-motivated method, this is a significant gap.
3. **Generalizability**: All validation is on mouse data (thymocyte + brain). Would this work on human tissues with more complex cell-type mixtures?
4. **Single-mTEC limitation**: The *Aire* finding is based on one sample. Replication is needed.
5. **Reference-based extension**: The paper mentions integration with multiome data as future work, but doesn't compare with existing reference-based deconvolution frameworks.
6. **Statistical testing**: The *Aire* locus findings lack formal statistical tests.
7. **Initialization sensitivity**: Random initialization with a single run (seed=42) and no multiple restarts, while THUNDER uses 10 restarts. How sensitive is RIPHAMMER to the initial seed?
8. **RIPHAMMER acronym**: Never expanded. Minor, but distracting.

### Where did I have to re-read or guess?

1. **Standard NMF's lower MAE vs. worse pure separation**: I had to re-read this paragraph to understand how a method can have lower error but worse cell-type separation. The explanation (conflating two types works for average proportions but fails for pure samples) is correct but could be presented more intuitively, perhaps with a worked example.
2. **K=20, M=20 scenario**: The tension between MAE = 0.034 (low) and r = 0.42 (poor) required re-reading. The explanation is in the text but could be signposted better.
3. **Aire locus resolution switch**: The main analysis is at 100 kb, but the *Aire* analysis is at 10 kb. I had to check the Methods to confirm how this was done (reprocessed at 10 kb for the region). This could be stated more explicitly in the Results.
4. **TAD boundary tolerance**: ±2 bins = 200 kb at 100 kb resolution seems generous. Since both methods use the same resolution and tolerance, the comparison is fair, but the absolute tolerance could be discussed.

### Was the paper self-contained?

**Mostly yes.** The paper is well-structured and follows a logical arc: motivation -> method -> simulation -> real validation -> biological application. The writing is clear and avoids excessive jargon. I could follow from start to finish without needing to consult external references.

**Minor gaps**:
- Figures are referenced but not included (expected for a draft). The text descriptions are sufficient but I would want to see the actual figures, especially Fig. 1 (method schematic), Fig. 3 (TAD structure comparison), and Fig. 6 (*Aire* locus).
- Computational performance is never discussed, which left me guessing about practical feasibility.
- The relationship between RIPHAMMER and the author's earlier work (Machima) is not mentioned. If RIPHAMMER is a reimplementation or extension of Machima concepts, that context would be useful. (I note this only because the author list overlaps with Machima.)

### Overall assessment

This is a clearly written methods paper with a compelling core idea (distance-band NMF for Hi-C deconvolution). The algorithmic advantage over THUNDER (better structural preservation via per-band L1 normalization, at the same resolution) is well-demonstrated. The validation is multi-tiered and honest about limitations -- the scHi-C results (r = 0.978 for K=3) are particularly convincing. The biological application to *Aire* provides a satisfying endpoint. The main weaknesses are: (1) no computational benchmarks despite scalability being a key claim, (2) limited validation data (small sample sizes, mouse only), and (3) the *Aire* finding, while biologically plausible, lacks statistical rigor and replication.

The paper would benefit from: a runtime/memory table, a comparison with standard NMF and THUNDER on the scHi-C data, explicit discussion of K selection in practice, and either formal testing or more cautious language around the *Aire* finding.
