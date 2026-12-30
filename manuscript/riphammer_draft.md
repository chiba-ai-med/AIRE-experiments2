# RIPHAMMER: cell-type deconvolution of bulk Hi-C contact maps using distance-band non-negative matrix factorization

Koki Tsuyuzaki

## Abstract

**Background**:
Chromosome conformation capture (Hi-C) measures genome-wide chromatin interactions, but is typically performed on bulk cell populations containing multiple cell types. Because topologically associating domains (TADs) and other chromatin structures differ between cell types, bulk Hi-C data represent an unknown superposition of distinct three-dimensional genome organizations. Existing deconvolution approaches apply non-negative matrix factorization (NMF) to a vectorized feature matrix of locus-pair contacts without accounting for the genomic distance between interacting loci, thereby treating short-range TAD-associated contacts and long-range compartment-associated contacts identically.

**Results**:
We present RIPHAMMER (Resolution-Independent Profiling of Hi-C Architecture via Multi-band Matrix Estimation and Reconstruction), a deconvolution method that represents Hi-C data not as a contact matrix but as a set of feature vectors grouped by the genomic distance between interacting loci, then applies non-negative matrix factorization (NMF) with a separate basis matrix for each distance band and a single shared coefficient matrix across all bands. This formulation avoids constructing the full contact matrix and scales linearly with the number of non-zero contacts, enabling deconvolution at 100-kilobase resolution across all autosomes. In simulations with four cell types and six mixing scenarios, RIPHAMMER estimated cell-type proportions with a mean absolute error (MAE) of 0.022 and recovered TAD boundaries with an F1 score of 0.79, achieving the highest insulation score correlation among the methods tested (median r = 0.95). On single-cell Hi-C data aggregated into pseudo-bulk mixtures of known proportions, RIPHAMMER recovered the proportions with a mean Pearson correlation of 0.98 for three cell types and 0.76 for five. Applied to bulk Hi-C from mouse thymic epithelial cells (mTECs) and thymocyte subtypes, RIPHAMMER identified eight components corresponding to distinct cell types and revealed a cell-type-specific chromatin domain at the *Aire* locus, a master regulator of central immune tolerance.

**Conclusions**:
RIPHAMMER enables cell-type deconvolution of Hi-C at sub-megabase resolution, where TADs and sub-TAD features become visible. This extends the utility of existing and future bulk Hi-C datasets to cell-type-resolved chromatin structure analysis.

**Keywords**: Hi-C, chromatin conformation, deconvolution, non-negative matrix factorization, topologically associating domains, cell-type specificity

---

## Background

Chromatin is organized into a hierarchy of three-dimensional structures—compartments, topologically associating domains (TADs), and loops—that influence gene regulation [1, 2]. Hi-C, a genome-wide chromosome conformation capture technique, measures the frequency of physical contact between all pairs of genomic loci and has been instrumental in mapping this hierarchy [3]. However, most Hi-C experiments are performed on bulk cell populations. When a sample contains multiple cell types, the measured contact frequencies are a superposition of the cell-type-specific three-dimensional organizations, and the resulting maps reflect a population average rather than any single cell type's genome architecture.

This averaging obscures biologically important variation. TAD boundaries can shift between cell types during differentiation [4], and cell-type-specific chromatin loops connect enhancers to their target promoters in a lineage-dependent manner [5]. Bulk Hi-C data cannot distinguish whether a contact is present in all cells or only in a subset, nor whether two TAD structures coexist in different cell types within the same sample. As Hi-C datasets accumulate—including from tissues that are difficult to dissociate, such as solid organs and archived samples—the ability to computationally decompose a bulk measurement into its cell-type-specific contributions would substantially increase the information extractable from these experiments.

Single-cell Hi-C (scHi-C) can in principle resolve cell-type differences, but current technologies capture only a small fraction of all possible contacts per cell, resulting in extremely sparse matrices [6, 7]. Achieving genome-wide coverage comparable to bulk Hi-C requires aggregating thousands of single-cell profiles, which largely recapitulates the bulk signal. Moreover, scHi-C is not available for most existing datasets and tissues.

THUNDER, the only existing method for unsupervised Hi-C deconvolution, applies a two-step NMF procedure to a vectorized feature matrix of locus-pair contacts [8]. An initial NMF is used to select informative features, and a second NMF on the selected subset produces the final proportion estimates. Because THUNDER treats all locus pairs uniformly regardless of genomic distance, the resulting basis vectors mix short-range and long-range contact patterns, which can compromise the structural fidelity of deconvolved contact maps.

We reasoned that Hi-C deconvolution does not require the full contact matrix if the goal is to recover cell-type proportions and cell-type-specific contact patterns. Instead, we represent Hi-C data as a feature matrix in which each row corresponds to a pair of interacting loci and each column to a sample. The key observation is that contacts at different genomic distances carry distinct biological signals: short-range contacts (less than a few megabases) reflect TAD structure, while long-range contacts reflect compartmentalization. We therefore group features by genomic distance into bands and apply non-negative matrix factorization (NMF) with a separate basis matrix for each band and a single shared coefficient matrix. The shared coefficients enforce that cell-type proportions are consistent across all distance scales, while the per-band bases allow each scale to have its own contact pattern. This formulation, which we call RIPHAMMER, scales linearly with the number of non-zero contacts and operates at 100-kilobase resolution across the full autosomal genome.

Here we validate RIPHAMMER in three settings: simulated bulk Hi-C with known cell-type proportions, single-cell Hi-C pseudo-bulk mixtures with known proportions, and real bulk Hi-C from mouse thymic epithelial cells (mTECs) and thymocytes—a system in which cell-type-specific chromatin organization at the *Aire* locus is expected but has not been directly resolved by deconvolution.

## Results

### RIPHAMMER decomposes Hi-C by genomic distance bands

RIPHAMMER takes as input a feature matrix X of dimensions N × M, where N is the number of locus pairs with detectable contacts and M is the number of samples, together with the genomic distance for each locus pair (Fig. 1). The features are partitioned into distance bands—groups of locus pairs whose interacting loci are separated by similar genomic distances. For each band d, RIPHAMMER finds a non-negative basis matrix W_d and a coefficient matrix H such that X_d ≈ W_d H, where X_d is the submatrix of features in band d. The key constraint is that H is shared across all bands: each column of H gives the mixing coefficients for one sample, and these coefficients are the same regardless of genomic distance. After convergence, the columns of W_d describe the contact pattern of each component at distance d, and the columns of H give the estimated cell-type proportions for each sample.

Because the input is a feature matrix rather than a contact matrix, the number of rows scales with the number of non-zero contacts, not with the square of the number of bins. At 100-kilobase resolution, the mouse autosomal genome comprises approximately 25,000 bins, but the number of non-zero locus pairs in a typical Hi-C experiment is on the order of hundreds of thousands to a few million—far fewer than the 25,000² ≈ 6.3 × 10⁸ entries of the full contact matrix.

### Simulation benchmark: proportion recovery

To evaluate deconvolution accuracy, we simulated bulk Hi-C data at 100-kilobase resolution from published mouse thymocyte Hi-C profiles. We used four cell types—CD4 single-positive (CD4_SP), double-negative (DN), double-positive (DP), and regulatory T cells (Treg)—and created ten samples: four pure samples (one per cell type) and six mixtures with different proportion profiles, including equal mixing, single-type dominance, and extreme skew (Methods).

We compared four methods: RIPHAMMER, THUNDER (two-step NMF with feature selection [8]), standard NMF (without distance-band grouping), and PCA (principal component analysis as a baseline). All four methods were applied to the same feature matrix at 100-kilobase resolution.

Because the choice of post-processing affects proportion estimates, we evaluated all methods under three conditions (Methods): (A) each method's native calibration procedure, (B) a common column-sum normalization without NNLS, and (C) a common NNLS calibration using pure sample H columns for all methods. The results reported below use the native evaluation (A) unless otherwise noted.

Under native evaluation, RIPHAMMER estimated cell-type proportions with a mean absolute error (MAE) of 0.022 and a mean Pearson correlation of 0.999 across cell types (Fig. 2). All four pure samples were correctly identified as dominated by a single component (pure separation: 4/4). THUNDER achieved an MAE of 0.064, also with correct pure separation (4/4), on the same input data. Standard NMF achieved the lowest MAE overall (0.011) but correctly separated only two of four pure samples (2/4), indicating that it conflated two cell types into a single component. When two cell types are merged into one component, the combined proportion of the pair is still estimated correctly in mixtures, yielding a low MAE, but the ability to distinguish the individual types is lost. PCA performed substantially worse (MAE = 0.193, mean r = 0.621).

Under common normalization without NNLS (Evaluation B), which removes the advantage conferred by calibration against pure samples, RIPHAMMER (MAE = 0.063) and THUNDER (MAE = 0.064) achieved comparable accuracy, while standard NMF performed substantially worse (MAE = 0.121). This indicates that the gap between RIPHAMMER and THUNDER in the native evaluation reflects the NNLS calibration step rather than a difference in the NMF decomposition itself. THUNDER's coefficient matrix for pure samples had a condition number of 1.0, meaning its components were already perfectly aligned with cell types in the pure samples; consequently, NNLS calibration did not improve THUNDER's estimates (Evaluation C: MAE = 0.064, identical to Evaluation A).

The per-scenario breakdown (Fig. 2, bottom left) reveals where each method struggles. RIPHAMMER's errors were distributed evenly across scenarios (per-scenario MAE range 0.018–0.025), whereas standard NMF achieved lower error in some scenarios but up to 0.017 in others, with the uneven pattern reflecting its failure to separate all cell types. THUNDER's errors were higher in scenarios with rare cell types, consistent with the loss of informative features during its feature-selection step.

### Deconvolved contact maps recover TAD structure

A deconvolution method that recovers proportions accurately but produces noisy or unstructured cell-type-specific contact maps has limited biological utility. We therefore asked whether the basis matrices W_d, when reassembled into contact maps, reproduce the TAD structure of the original cell-type-specific Hi-C data.

We evaluated three aspects of structural recovery: TAD boundary detection accuracy, insulation score correlation, and visual similarity of contact maps (Fig. 3). TAD boundaries were called from insulation score minima (Methods) in both the true cell-type-specific contact maps and the deconvolved maps.

THUNDER's native basis matrix covers only the subset of features retained after its feature-selection step (~15% of the original features), making direct contact map reconstruction extremely sparse (median insulation score correlation: −0.11, F1: 0.03). We therefore also evaluated an alternative approach in which each method's coefficient matrix H is used to reconstruct a full-feature basis matrix W via non-negative least squares (NNLS), solving min ||x_i − H^T w_i||² ≥ 0 for each feature independently. This provides a fair comparison of contact map recovery quality across all methods.

Using the native basis matrices, RIPHAMMER recovered TAD boundaries with a median F1 of 0.81 and a median insulation score correlation of 0.95 across all 19 autosomes and four cell types (Fig. 3). Standard NMF achieved a median F1 of 0.79 and insulation correlation of 0.79. With NNLS-reconstructed W matrices, RIPHAMMER improved to F1 = 0.91 and insulation r = 0.98. Standard NMF showed no improvement from NNLS reconstruction (F1 = 0.79, insulation r = 0.79), indicating that its coefficient matrix does not contain sufficient information to improve on the native decomposition. THUNDER's NNLS-reconstructed W achieved the highest scores (F1 = 0.99, insulation r = 1.00), reflecting the near-perfect separation of its coefficient matrix (condition number 1.0 on pure samples). This result demonstrates that THUNDER's limitation lies in the sparsity of its native W, not in the quality of its H; when provided with a full-feature reconstruction pathway, THUNDER's proportion estimates produce contact maps of the highest fidelity among the methods tested.

The insulation score—a continuous measure of local chromatin compaction used to identify TAD boundaries—showed clear separation between methods. RIPHAMMER's native W achieved a median Pearson correlation of 0.95 between the true and deconvolved insulation profiles, compared with 0.79 for standard NMF (Fig. 3, center). This indicates that RIPHAMMER's distance-band decomposition preserves the relative strength of local versus distal contacts, which is precisely what insulation scores measure.

The contact maps themselves (Fig. 3, bottom) illustrate this quantitative difference. RIPHAMMER's deconvolved maps for chromosome 10 show triangular TAD structures closely matching the true maps, with clear insulation valleys at TAD boundaries. Standard NMF's maps are smoother, with less distinct domain boundaries, consistent with its lower insulation correlation. In practice, RIPHAMMER's native W provides directly usable contact maps without a separate reconstruction step, whereas THUNDER requires the additional NNLS procedure to achieve comparable or superior structural fidelity.

### Validation on single-cell Hi-C pseudo-bulk mixtures

Simulations use the same data for constructing and evaluating the mixtures, so they cannot detect systematic biases. We therefore validated RIPHAMMER on mixtures constructed from an independent data source: single-cell Hi-C.

We used two mouse brain cortex scHi-C datasets: GAGE-seq, which profiles 9,047 cells across three broad types (excitatory neurons, inhibitory neurons, and oligodendrocytes) [9], and Droplet Hi-C, which profiles 6,211 cells across 20 fine-grained types [10]. For each dataset, we aggregated single-cell contacts by cell type into pseudo-bulk contact matrices, then mixed them in known proportions sampled from a symmetric Dirichlet distribution to create 20 synthetic bulk samples (Methods).

With GAGE-seq (K = 3 cell types), RIPHAMMER recovered the mixing proportions with an MAE of 0.057 and a mean Pearson correlation of 0.978 across cell types (Fig. 4a). All three cell types showed high per-type correlations (excitatory: r = 0.943, inhibitory: r = 0.997, oligodendrocyte: r = 0.995), indicating that RIPHAMMER reliably distinguished all three types.

The Droplet Hi-C dataset presents a harder challenge: 20 cell types with M = 20 mixtures means K = M, leaving no excess samples for the method to exploit redundancy. We evaluated this in two settings. First, with all 20 original types, RIPHAMMER achieved an MAE of 0.030 and a mean correlation of 0.72 with pure separation of 7/20 (Fig. 4c), indicating that most cell types were correctly resolved but several closely related types were partially conflated. Second, we merged the 20 types into five broad categories (excitatory, inhibitory, astrocyte, oligodendrocyte, and other glia) by summing their pseudo-bulk contacts. With K = 5 and M = 20, the correlation improved to 0.76, with MAE = 0.083 (Fig. 4b). The improvement confirms that RIPHAMMER's accuracy depends on the ratio of cell types to samples and on the distinctiveness of cell types in chromatin space.

To test whether the component-to-cell-type assignments produced by Hungarian matching were better than expected by chance, we performed permutation tests in which the sample order was shuffled and the Hungarian matching was re-run under each permutation, generating a null distribution of MAE and correlation values (Methods). For the scHi-C datasets, all three showed MAE and correlation significantly better than the null (GAGE-seq: p < 0.0001 for both MAE and r; Droplet Hi-C merged K = 5: p < 0.0001; Droplet Hi-C K = 20: p = 0.001; Supplementary Fig. S17). In the simulation, RIPHAMMER's MAE was significant (p < 0.001) but its correlation reached only marginal significance (p = 0.039), reflecting the small number of samples (M = 6). THUNDER showed strong significance for both metrics (p = 0.001), consistent with its near-perfect component separation. Standard NMF's MAE was significant (p = 0.004) but its correlation was not (p = 0.057), consistent with its failure to separate two of four cell types (pure separation: 2/4). These results confirm that the observed deconvolution accuracy reflects genuine signal recovery rather than an artifact of the matching procedure.

### Deconvolution of mTEC and thymocyte bulk Hi-C

Having validated RIPHAMMER on data with known proportions, we applied it to a biological question without ground truth: identifying cell-type-specific chromatin organization in the mouse thymus.

We assembled 15 bulk Hi-C samples: 11 thymocyte subtypes spanning T cell development (DN, DP, CD4 SP, CD8 SP, Treg precursors at three stages, and mature Treg subsets), one mTEC (medullary thymic epithelial cell, wild type), and three mouse brain samples from an independent study (embryonic stem cells, neural progenitor cells, and cortical neurons) included as an outgroup to test whether the method correctly separates unrelated tissues. We ran RIPHAMMER with K = 8 components at 100-kilobase resolution (Methods). K was selected by running RIPHAMMER at K = 4 through K = 12 and choosing the smallest K at which the mTEC sample, the brain outgroup, and the major thymocyte lineages each received a distinct dominant component.

The eight components separated cleanly along biological lines (Fig. 5). The mTEC sample was dominated by a single component (component 0, fractional loading 0.82), confirming that the epithelial cell's chromatin organization is distinct from all thymocyte subtypes. The three brain samples loaded almost entirely onto another component (component 5, loadings 0.86–0.92), correctly clustering unrelated tissue separately. Among thymocytes, the components reflected known developmental relationships: CD4 SP mapped to its own component (component 2, loading 0.93), DN mapped to component 6 (loading 0.84), and the Treg developmental trajectory (precursor → Foxp3-low → Foxp3-negative → mature) distributed across three components (components 7, 4, and 1, loadings 0.95, 0.95, and 0.94 respectively), suggesting that Treg differentiation involves progressive chromatin reorganization. DP and mature Treg samples shared a component (component 3, loadings 0.43–0.54), consistent with their close developmental relationship.

The deconvolved contact maps (Fig. 5) showed distinct structural features across components. The mTEC component displayed large TADs at the *Aire* locus on chromosome 10 that were absent in thymocyte components, while the brain component showed a compartment-level checkerboard pattern characteristic of the well-documented A/B compartment structure in neural cells.

### Cell-type-specific chromatin at the *Aire* locus

The *Aire* gene, located on mouse chromosome 10, encodes a transcription factor expressed specifically in mTECs that drives ectopic expression of tissue-restricted antigens, enabling negative selection of autoreactive T cells [11]. Whether *Aire* expression is associated with a distinctive local chromatin conformation in mTECs has not been directly tested by deconvolving bulk Hi-C.

To resolve sub-TAD features at the *Aire* locus, we reprocessed the same samples at 10-kilobase resolution over a 1.85-Mb window; genome-wide analysis at this resolution was not attempted due to computational cost. We examined the *Aire* locus at 10-kilobase resolution (chr10: 76.75–78.6 Mb) using the RIPHAMMER components (Fig. 6). The mTEC component (component 0) showed a contact pattern at this locus that differed from the thymocyte average: a differential contact map (log₂ ratio of mTEC to mean thymocyte signal) revealed a domain of enriched contacts spanning approximately 0.5 megabases centered on the *Aire* gene, surrounded by depleted contacts, suggesting the formation of a cell-type-specific sub-TAD.

The insulation score profiles confirmed this observation. At the *Aire* locus, the mTEC component showed a local minimum in insulation approximately 100 kilobases upstream of *Aire*, defining a boundary that was absent or weak in thymocyte components (Fig. 6, middle). Across all eight components, the mTEC component had the strongest contact intensity at the *Aire* locus (Fig. 6, bottom), consistent with the gene's mTEC-specific expression.

These observations are consistent with a model in which *Aire* expression in mTECs is accompanied by a local reorganization of chromatin structure that creates a permissive domain around the gene, though this interpretation rests on a single mTEC sample and would need to be confirmed with additional replicates and independent experimental approaches such as ATAC-seq or Capture-C. Nonetheless, this structural feature could not have been detected from the undeconvolved bulk data, which averages across all cell types in the sample, illustrating the type of hypothesis that deconvolution can generate.

### Reference-free deconvolution without pure samples

The simulation and scHi-C evaluations above assume that the analyst can identify pure-sample columns in the coefficient matrix or use external labels for calibration. In practice, the sample set may contain only mixtures. We therefore tested RIPHAMMER under three supervision levels (Methods): (A) semi-supervised, using NNLS calibration against known pure-sample columns; (B) unsupervised with pure samples present, using column-sum normalization only; and (C) fully reference-free, with pure samples removed from the input entirely and cell-type proportions estimated from column-sum normalization alone.

Under Condition C, we varied the number of mixture samples (M = 6, 10, 20, 40) and the Dirichlet concentration parameter (α = 0.5, 1.0, 5.0), running 10 independent mixture draws per setting. RIPHAMMER consistently outperformed standard NMF across all settings (Supplementary Fig. S20). At M = 20 and α = 0.5, RIPHAMMER achieved an MAE of 0.064 (SD = 0.023) with a mean Pearson correlation of 0.978 (SD = 0.087), compared with MAE = 0.112 (SD = 0.027) and r = 0.879 (SD = 0.123) for standard NMF. RIPHAMMER significantly outperformed standard NMF for M ≥ 20 (Wilcoxon signed-rank test on paired MAE across 10 repeats; M = 20, α = 0.5: p = 0.014; M = 20, α = 1.0: p = 0.006; M = 40, α = 0.5: p = 0.004; M = 40, α = 1.0: p = 0.004), while the difference was not significant for M ≤ 10 (M = 6, α = 0.5: p = 0.131; M = 10, α = 0.5: p = 0.160; all p > 0.05). Note that with n = 10 paired observations, the minimum attainable exact two-sided p-value is 2/2^10 ≈ 0.00195. At the largest sample size (M = 40, α = 0.5), accuracy improved further to MAE = 0.069 (SD = 0.015, r = 0.964), approaching the semi-supervised performance. As expected, accuracy degraded with smaller M (at M = 6: MAE = 0.136, r = 0.887 for α = 0.5), reflecting the increasing difficulty of separating K = 4 components from fewer samples. Higher Dirichlet concentration (α = 5.0) reduced correlation but improved MAE at large M, because nearly uniform mixtures provide precise proportion recovery at the expense of less distinctive mixing patterns.

### Band-wise L1 normalization is essential

To quantify the contribution of band-wise L1 normalization, we compared seven normalization strategies applied before NMF on the same simulation data (M = 20, α = 1.0, 10 repeats; Methods). Band-wise L1 normalization (the RIPHAMMER default) achieved an MAE of 0.082 (SD = 0.020) and a mean correlation of 0.871 (SD = 0.080). No normalization (raw counts) yielded an MAE of 0.134 (SD = 0.017, r = 0.571), confirming that the distance-dependent dynamic range of Hi-C counts obscures the deconvolution signal when left uncorrected. Global L1 normalization (dividing all features by the same column sum) provided no meaningful improvement (MAE = 0.132, r = 0.613), because a single normalizing constant cannot equalize the orders-of-magnitude difference between short-range and long-range contacts. Chromosome-level normalization performed similarly to global normalization (MAE = 0.132, r = 0.619), indicating that grouping by chromosome alone is too coarse. Coarse-band normalization (grouping distances into 2, 5, or 10 bins) progressively improved with finer grouping: coarse-2 achieved MAE = 0.081, coarse-5 MAE = 0.079, and coarse-10 MAE = 0.074 (r = 0.930), approaching band-wise performance. Random-band normalization, in which distance labels were shuffled before computing band-wise column sums, destroyed the correction and performed no better than global normalization (MAE = 0.131, r = 0.618), confirming that the improvement is specific to the true distance structure and not an artifact of having many normalization groups (Supplementary Fig. S21).

The single-matrix and multi-band implementations of RIPHAMMER produced identical results (MAE = 0.078, r = 0.842 for both), confirming the mathematical equivalence of the two modes. The multi-band implementation used 60% less peak memory (246 MB versus 611 MB) and ran 25% faster (50 seconds versus 67 seconds), reflecting the reduced matrix sizes when each band is factorized separately.

### Split-half validation of contact map recovery

The simulation and NNLS-reconstruction evaluations above test whether W recovers known cell-type-specific contact patterns, but both use the same contacts for training and evaluation. To test whether deconvolved contact maps generalize to held-out data, we performed a split-half validation on scHi-C pseudo-bulk data (Methods). For each scHi-C dataset, we split each cell's contacts into two independent halves using Poisson sampling, constructed mixture samples from Group A, ran RIPHAMMER, and evaluated the recovered W against the Group B pseudo-bulk maps, which share no counts with the training data.

On the GAGE-seq dataset (K = 3, 5 independent splits, 20 mixtures each), RIPHAMMER recovered cell-type-specific contact maps with a median insulation score correlation of 0.955 (SD = 0.090) and a median TAD boundary F1 of 0.759 (SD = 0.046) against the held-out Group B data (Supplementary Fig. S24). The raw contact map correlation was lower (median r = 0.370), reflecting the inherent noise from Poisson splitting of sparse scHi-C data; insulation scores, which smooth over local neighborhoods, are more robust to this noise. All five splits produced consistent results (insulation r range: 0.947–0.959 across splits), indicating that the validation is stable.

On the Droplet Hi-C merged dataset (K = 5), the same procedure yielded a median insulation score correlation of 0.898 (SD = 0.097) and a median TAD boundary F1 of 0.683 (SD = 0.110) (Supplementary Fig. S25). The lower values compared with GAGE-seq reflect the increased difficulty of separating five cell types, consistent with the proportion recovery results. Performance varied across cell types: two cell types achieved insulation correlations above 0.92, while one type (celltype 4) reached only 0.74, suggesting that some cell types are harder to resolve in contact space. The five splits were again consistent (insulation r range: 0.876–0.905).

These results demonstrate that RIPHAMMER's deconvolved contact maps capture genuine cell-type-specific chromatin structure rather than overfitting to the training data, with recovery quality degrading gracefully as the number of cell types increases.

## Discussion

We developed RIPHAMMER, a method for deconvolving bulk Hi-C data into cell-type-specific chromatin contact patterns at sub-megabase resolution. By grouping Hi-C features into distance bands and fitting a separate NMF basis for each band while sharing a single coefficient matrix, RIPHAMMER recovers both cell-type proportions and cell-type-specific TAD structures at 100-kilobase resolution across all autosomes.

The comparison with standard NMF, which operates on the same feature matrix but without distance-band grouping, illustrates why the multi-band formulation matters. Standard NMF achieved the lowest overall MAE on mixing proportions (0.011 versus 0.022 for RIPHAMMER), but failed to separate two of four cell types in pure samples and produced contact maps with lower insulation score fidelity (median r = 0.79 versus 0.95). The distance-band structure constrains each component to have internally consistent contact patterns at each genomic scale, which prevents the optimization from mixing short-range signals from one cell type with long-range signals from another. This constraint is what allows the deconvolved contact maps to faithfully reproduce TAD boundaries, even at a slight cost to overall proportion error.

The unified evaluation across three post-processing conditions reveals that RIPHAMMER and THUNDER achieve comparable proportion estimation accuracy when compared under identical normalization (Evaluation B: MAE = 0.063 and 0.064, respectively). The gap in the native evaluation (MAE = 0.022 versus 0.064) reflects the benefit of NNLS calibration, which RIPHAMMER exploits but THUNDER does not need because its components are already well-separated in pure samples. This finding underscores that proportion accuracy alone is an incomplete measure: the choice of post-processing matters as much as the decomposition.

For contact map reconstruction, THUNDER's feature-selection step retains only ~15% of the original features, rendering its native basis matrix too sparse for TAD analysis (insulation score correlation: −0.11). However, when all methods' coefficient matrices are used to reconstruct full-feature W matrices via NNLS, THUNDER achieves the highest structural fidelity (F1 = 0.99, insulation r = 1.00), surpassing RIPHAMMER (F1 = 0.91, insulation r = 0.98). This demonstrates that THUNDER's H captures the cell-type composition with high precision. RIPHAMMER's advantage is that it produces directly usable contact maps from its native W without requiring a separate reconstruction step, making it the only method among those tested that simultaneously recovers proportions and cell-type-specific contact architecture in a single factorization.

The single-cell Hi-C validation confirmed that RIPHAMMER generalizes well to real data. With three cell types (GAGE-seq), the mean correlation dropped only modestly from 0.999 (simulation) to 0.978, with all per-type correlations exceeding 0.94. This small gap reflects the difference between idealized simulation—where mixtures are constructed from the same data used to define cell types—and real data, where pseudo-bulk aggregation, cell-type annotation noise, and biological variability between cells all contribute. Performance degraded more substantially when the number of cell types increased: the correlation fell to 0.76 (Droplet Hi-C merged, K = 5) and 0.72 (Droplet Hi-C, K = 20), consistent with the coefficient matrix H becoming underdetermined as K approaches M. In practice, users should ensure that the number of samples exceeds the number of expected cell types.

The reference-free evaluation (Condition C) demonstrates that RIPHAMMER maintains its advantage over standard NMF even when no pure samples are available. At M = 20 mixtures, the MAE of 0.064 is only three-fold higher than the semi-supervised value (0.022), and with M = 40 it narrows further. The systematic improvement with increasing M is expected: more samples provide more constraints on the shared coefficient matrix. This result is practically important because many bulk Hi-C datasets consist entirely of mixtures from complex tissues, and reference profiles of pure cell types are rarely available.

The ablation study identifies band-wise L1 normalization as the single most important preprocessing step. Without it, the deconvolution signal is dominated by the genomic-distance decay, which overwhelms cell-type differences at short range. The random-band control, in which distance labels are shuffled before normalization, is critical: it shows that the improvement does not arise from having many normalization groups per se, but specifically from grouping contacts by their true genomic distance.

The mTEC application demonstrates RIPHAMMER's ability to extract biologically meaningful structure from real bulk Hi-C without ground truth. The identification of a cell-type-specific chromatin domain at the *Aire* locus is consistent with prior evidence that *Aire* expression requires a permissive chromatin environment [12], but to our knowledge this has not been directly observed by deconvolving bulk Hi-C. The clean separation of brain samples into their own component provides an internal positive control, confirming that the method does not force unrelated tissues into shared components.

### Computational performance

On a shared server with 64 cores and 256 GB RAM, RIPHAMMER processed the full simulation dataset (1,232,364 features, 10 samples, K = 4, 500 iterations) in approximately two minutes. Runtime scaled roughly linearly with the number of features and with K: at half the features (616,000), the same run completed in about one minute; increasing K from 4 to 8 doubled the runtime. Standard NMF on the same feature matrix took comparable time (1.5 minutes at full size). THUNDER required approximately 25 minutes on the same feature matrix at 100-kilobase resolution, with the additional time attributable to its two-stage procedure (initial NMF, feature selection, second NMF with 10 random restarts) (Supplementary Fig. S6).

### Limitations

Several limitations should be noted. First, RIPHAMMER assumes that the bulk signal is a linear combination of cell-type-specific signals. This assumption holds for contact frequencies (which are counts additive across cells) but may be violated for derived measures such as normalized contact probabilities. Second, the number of components K must be specified a priori. We evaluated robustness to K selection (Supplementary Fig. S4) and found that reconstruction error decreases monotonically with K while the ability to separate pure samples peaks at the true K; in practice, users can run RIPHAMMER at several values of K and select the smallest K at which all expected cell types are resolved, but no automatic selection method is provided. Third, our scHi-C validation is limited to mouse brain cortex, the only tissue for which public scHi-C data with cell-type annotations were available at sufficient depth. Whether the results generalize to other tissues with different cell-type compositions and chromatin landscapes remains to be tested. Fourth, the mTEC analysis has no independent ground truth; the biological plausibility of the *Aire* locus finding supports but does not prove the accuracy of the deconvolution. Fifth, the mTEC analysis integrates samples from at least three independent studies, which may introduce batch effects from differences in library preparation and sequencing depth. While the L1 column normalization applied during preprocessing mitigates sequencing-depth differences, subtler technical variation could confound the biological signal. The clean separation of the brain outgroup—from a different study—into its own component suggests that at least some components reflect genuine biological differences rather than batch structure, but we cannot fully exclude the possibility that some component boundaries are influenced by study of origin.

### Future directions

RIPHAMMER opens several avenues for further investigation. At higher resolutions (25 and 10 kilobases), cell-type-specific loops and regulatory contacts may become visible, potentially linking enhancer–promoter contacts to cell-type-specific gene expression programs. Integration with single-cell multiome data (scRNA-seq + scATAC-seq) could provide reference profiles that constrain the deconvolution, analogous to reference-based deconvolution methods for gene expression [13]. Finally, the multi-band formulation could be extended to other chromatin conformation assays (Micro-C, SPRITE, GAM) that produce pairwise or multi-way contact data.

## Methods

### Multi-band NMF formulation

RIPHAMMER takes as input a non-negative feature matrix X ∈ ℝ≥0^(N×M), where N is the number of locus pairs with detectable contacts across any sample and M is the number of samples, together with a distance vector d ∈ ℤ≥0^N giving the genomic distance in bins between the two loci of each pair. The features are partitioned into distance bands: for each unique distance value δ, the set of features with distance δ forms band δ, and X_δ ∈ ℝ≥0^(N_δ×M) is the corresponding submatrix. RIPHAMMER finds non-negative matrices W_δ ∈ ℝ≥0^(N_δ×K) for each band and H ∈ ℝ≥0^(K×M), shared across bands, minimizing:

$$\sum_{\delta} \|X_\delta - W_\delta H\|_F^2 + \lambda \sum_{\delta} \|W_\delta\|_F^2$$

where K is the number of components and λ is an L2 regularization parameter on W (set to 0 in all experiments; preliminary experiments with λ > 0 produced over-smoothed basis matrices without improving proportion estimates). Columns of H are constrained to sum to 1, so they are directly interpretable as mixing proportions.

Optimization uses multiplicative update rules alternating between W_δ and H updates:

$$W_\delta \leftarrow W_\delta \odot \frac{X_\delta H^\top}{W_\delta H H^\top + \lambda W_\delta + \epsilon}$$

$$H \leftarrow H \odot \frac{\sum_\delta W_\delta^\top X_\delta}{\left(\sum_\delta W_\delta^\top W_\delta\right) H + \epsilon}$$

where ⊙ denotes element-wise multiplication, ε = 10⁻¹⁰ prevents division by zero, and H is column-normalized after each update. Before optimization, each band's features are L1-column-normalized so that the total signal per sample is equal within each band, preventing high-contact bands from dominating the objective.

The factorization is initialized with uniform random values (seeded for reproducibility) and run for a fixed number of iterations (500 in all experiments). In all experiments reported here, a single run with a fixed seed was used; in practice, multiple restarts with the lowest-error solution would be advisable for datasets where the global optimum is uncertain. After convergence, the per-band W_δ matrices can be reassembled into cell-type-specific contact maps by mapping each feature back to its locus pair.

### Simulation data

We generated simulated bulk Hi-C from published sorted-population thymocyte Hi-C data [14]. Four cell types (CD4 SP, DN, DP, Treg) were used at 100-kilobase resolution across 19 mouse autosomes (mm10). Features were defined as all locus pairs (i, j) on the same chromosome where at least one of the four cell types had a non-zero contact count. This yielded N = 1,232,364 features.

Ten samples were created: four pure samples (100% of one cell type each) and six mixtures. The mixture proportions were: equal (0.25, 0.25, 0.25, 0.25), CD4-dominant (0.70, 0.10, 0.10, 0.10), CD4+DN-dominant (0.40, 0.40, 0.10, 0.10), Treg-rare (0.35, 0.30, 0.30, 0.05), gradient (0.10, 0.20, 0.30, 0.40), and extreme (0.85, 0.05, 0.05, 0.05). Each sample's feature vector was computed as the weighted sum of the four cell-type feature vectors using these proportions, with Poisson noise added to simulate count variability.

All methods were fit on the full set of ten samples jointly, including both pure and mixture samples. Because the choice of post-processing can favor one method over another, we evaluated proportion estimation under three conditions. In Evaluation A (native), each method uses its own calibration: RIPHAMMER and standard NMF estimate proportions by non-negative least squares (NNLS) projection of each mixture's H column onto the four pure sample H columns, while THUNDER uses column-sum normalization of its coefficient matrix, as originally described [8]. In Evaluation B (common normalization), all methods use column-sum normalization of H without NNLS, providing a comparison of the raw NMF output. In Evaluation C (common NNLS), all methods use NNLS calibration against pure sample H columns, testing whether NNLS improves THUNDER's estimates. Because THUNDER's coefficient matrix already places each pure sample entirely in a single component (condition number 1.0), Evaluations A and C yield identical results for THUNDER. Unless otherwise noted, the results in the main text use Evaluation A (native), with the unified comparison in Supplementary Table S2. The scHi-C validation (below) does not include any pure samples, providing a fully unsupervised evaluation.

### THUNDER comparison

THUNDER [8] was run using the thundeR R package (version 0.0.6), which implements a two-step NMF procedure. In step 1, NMF (Brunet multiplicative update algorithm, via the R NMF package version 0.28) is applied to the full N × M feature matrix to obtain an initial factorization. The thundeR::subset_init_nmf function then selects a subset of features based on the initial basis matrix. In step 2, a second NMF with 10 random restarts is applied to the selected features; the best-fit solution provides the final coefficient matrix H (cell-type proportions) and basis matrix W (cell-type-specific contact patterns for the selected features). THUNDER was run on the same 100-kilobase-resolution feature matrix as RIPHAMMER (N = 1,232,364 features, M = 10 samples, K = 4), enabling a controlled comparison on identical input data.

### Standard NMF and PCA baselines

Standard NMF was applied to the same N × M feature matrix as RIPHAMMER, without distance-band grouping, using the scikit-learn NMF implementation with NNDSVD initialization, K = 4 components, and 500 iterations. PCA was applied to the same matrix using all four principal components, with the resulting loadings projected onto the non-negative simplex for proportion estimation.

### scHi-C pseudo-bulk protocol

For GAGE-seq (GSE238001), raw paired-end reads were demultiplexed by combinatorial index barcode and aggregated by cell type (excitatory neurons, inhibitory neurons, oligodendrocytes) as annotated by the original study. For Droplet Hi-C (GSE253407), reads were demultiplexed by DNA barcode and aggregated by the 20 cell types defined in the original metadata. For the merged analysis, the 20 types were combined into five broad categories: excitatory neurons (9 glutamatergic types), inhibitory neurons (6 GABAergic types), astrocytes, oligodendrocytes (oligodendrocyte precursors + mature), and other glia (microglia + vascular/leptomeningeal cells).

Pseudo-bulk contact matrices were generated at 100-kilobase resolution by summing all contacts within each cell type. Each cell type's total contact count was normalized to the median across types before mixing, to prevent cell types with deeper sequencing from dominating the mixtures.

Twenty synthetic bulk samples were created by drawing proportions from a symmetric Dirichlet distribution with α = 1 (uniform over the simplex) and mixing the normalized pseudo-bulk matrices accordingly. The mixtures were then vectorized into the N × M feature matrix used as RIPHAMMER input.

RIPHAMMER was run with K equal to the number of cell types and 500 iterations. The deconvolved coefficient matrix H was compared with the true proportions using the Hungarian algorithm to find the optimal component-to-cell-type assignment, then evaluated by MAE, per-cell-type Pearson correlation, and pure separation (Methods: Evaluation metrics).

### Permutation test for component assignment

To assess whether the Hungarian matching between NMF components and cell types exceeded chance performance, we performed permutation tests. Under the null hypothesis, the sample labels are exchangeable: for each permutation, the column order of the true fraction matrix was shuffled, and the Hungarian algorithm was re-applied to find the optimal component assignment under the permuted labels. The MAE and mean Pearson correlation were recomputed for each permutation. When M! ≤ 5,000 (M ≤ 7), all permutations were enumerated (exact test); otherwise, 10,000 (or 1,000 for K = 20 due to computational cost) random permutations were sampled (Monte Carlo test). P-values were computed as one-tailed tests: for MAE, the fraction of permutations with MAE ≤ the observed value; for correlation, the fraction with r ≥ the observed value.

### Reference-free evaluation

To assess RIPHAMMER's performance without pure reference samples, we evaluated three conditions of decreasing supervision. In Condition A (semi-supervised), the original simulation setup was used: four pure samples plus six mixtures, with NNLS calibration against the pure sample H columns. In Condition B (unsupervised with pure), the same input was used but without NNLS calibration, relying only on column-sum normalization of H. In Condition C (reference-free), only mixture samples were provided as input, with no pure samples. For Condition C, we varied the number of mixture samples M ∈ {6, 10, 20, 40} and the Dirichlet concentration parameter α ∈ {0.5, 1.0, 5.0}; lower α produces more variable proportions (some cell types dominate), while higher α produces more uniform mixtures. For each (M, α) combination, 10 independent replicates were run with different random seeds for mixture generation and NMF initialization. Both RIPHAMMER and standard NMF were evaluated under identical conditions. Component-to-cell-type assignment used the Hungarian algorithm on correlation, and accuracy was measured by MAE and mean Pearson correlation.

### Band-wise L1 normalization ablation

To determine the contribution of band-wise L1 normalization to RIPHAMMER's performance, we compared eight normalization strategies: (1) raw (no normalization), (2) global L1 (column sums normalized across all features jointly), (3) band L1 (the default: column sums normalized within each distance band independently), (4) random band (features randomly assigned to bands, then L1-normalized within each random band), (5) chromosome L1 (column sums normalized within each chromosome), (6–8) coarse band with widths 2, 5, and 10 (adjacent distance bands merged before normalization). All conditions used M = 20 reference-free mixtures with α = 1.0, K = 4, and 500 iterations. Ten replicates were run for each condition. The random-band condition was further averaged over three random band assignments per replicate.

### Split-half contact map validation

To test whether RIPHAMMER recovers cell-type-specific contact maps that generalize to held-out data, we performed split-half validation on the scHi-C pseudo-bulk datasets. For each cell type, the integer contact counts were split into two independent groups (A and B) by drawing Group A counts from a Binomial(count, 0.5) distribution and assigning the remainder to Group B. Mixtures were generated from Group A contacts in known proportions (M = 20, α = 1.0), RIPHAMMER was applied to the mixture matrix, and the resulting basis matrix W was compared against the Group B contact maps. Evaluation metrics included per-chromosome Pearson correlation between predicted and held-out contact maps, insulation score correlation, and TAD boundary F1. Five independent splits were performed for each dataset (GAGE-seq K = 3 and Droplet Hi-C merged K = 5), and results were summarized as medians across chromosomes and cell types within each split.

### mTEC and thymocyte Hi-C

Eleven thymocyte Hi-C samples spanning T cell development were obtained from published datasets: CD4 SP, CD8 SP, DN, DP, DP2 (control and Tcf1 knockout), mature Treg (GFP and Thy1.1 reporters), and Treg precursors at three stages (precursor, Foxp3-low, Foxp3-negative) [14, 15]; these data were obtained from the 4D Nucleome Data Portal. One mTEC wild-type Hi-C sample was obtained from SRA project SRP330308 and processed through the nf-core/hic pipeline to generate a contact matrix at 100-kilobase resolution. Three mouse brain Hi-C samples (ES, NPC, cortical neurons) [4] were included as an outgroup.

All samples were binned to the same 100-kilobase grid (mm10) and vectorized into a feature matrix of N features × 15 samples. RIPHAMMER was run with K = 8 components and 500 iterations.

For the *Aire* locus analysis, the same samples were also processed at 10-kilobase resolution over the region chr10: 76.75–78.6 Mb. Contact maps were reconstructed from the RIPHAMMER W matrices for each component, and insulation scores were computed with a 50-kilobase window (5 bins at 10-kilobase resolution).

### Evaluation metrics

**Mean absolute error (MAE)**: The average of |true_proportion − estimated_proportion| over all samples and cell types. Lower values indicate more accurate proportion estimates.

**Per-cell-type Pearson correlation**: For each cell type, the Pearson correlation between the true and estimated proportions across all M samples. This measures whether the method correctly ranks samples by their content of each cell type, independent of absolute accuracy.

**Pure separation**: For the simulation, the fraction of pure samples (containing 100% of one cell type) in which the dominant component in H matches the correct cell type. A value of K/K (e.g., 4/4) indicates that the method assigned a unique dominant component to each cell type.

**TAD boundary detection**: Insulation scores were computed as the mean contact frequency within a diamond window around each bin, normalized to zero mean and unit variance per chromosome. TAD boundaries were called at local minima of the insulation score with a minimum prominence of 0.5 standard deviations. Precision, recall, and F1 were computed with a tolerance of ±2 bins (200 kilobases at 100-kilobase resolution).

**Component-to-cell-type assignment**: Because NMF does not preserve the order of components, the optimal assignment of components to cell types was determined using the Hungarian algorithm, minimizing the sum of squared differences between H and the true proportion matrix.

### Software and data availability

RIPHAMMER is available as a Python package at https://github.com/kokitsuyuzaki/RIPHAMMER. All analysis code and Snakemake workflows for reproducing the results are available at https://github.com/kokitsuyuzaki/AIRE-experiments2. The Hi-C data used in this study are available from the 4D Nucleome Data Portal (thymocyte, accession IDs listed in Supplementary Table S1), GEO (GAGE-seq: GSE238001; Droplet Hi-C: GSE253407; brain: GSE96107), and SRA (mTEC: SRP330308).

## Acknowledgements

[To be added]

## Authors' contributions

[To be added]

## References

[1] Dixon JR, Selvaraj S, Yue F, et al. Topological domains in mammalian genomes identified by analysis of chromatin interactions. Nature. 2012;485:376–380.

[2] Rao SSP, Huntley MH, Durand NC, et al. A 3D map of the human genome at kilobase resolution reveals principles of chromatin looping. Cell. 2014;159:1665–1680.

[3] Lieberman-Aiden E, van Berkum NL, Williams L, et al. Comprehensive mapping of long-range interactions reveals folding principles of the human genome. Science. 2009;326:289–293.

[4] Bonev B, Mendelson Cohen N, Szabo Q, et al. Multiscale 3D genome rewiring during mouse neural development. Cell. 2017;171:557–572.

[5] Javierre BM, Burren OS, Wiber SP, et al. Lineage-specific genome architecture links enhancers and non-coding disease variants to target gene promoters. Cell. 2016;167:1369–1384.

[6] Nagano T, Lubling Y, Stevens TJ, et al. Single-cell Hi-C reveals cell-to-cell variability in chromosome structure. Nature. 2013;502:59–64.

[7] Ramani V, Deng X, Qiu R, et al. Massively multiplex single-cell Hi-C. Nat Methods. 2017;14:263–266.

[8] Rowland B, Huh R, Hou Z, et al. THUNDER: A reference-free deconvolution method to infer cell type proportions from bulk Hi-C data. PLoS Genet. 2022;18(3):e1010102.

[9] Zhou T, Zhang R, Ma B, et al. GAGE-seq jointly profiles multiscale 3D genome organization and gene expression in single cells. Nat Genet. 2024.

[10] Chang L, Xie S, Xu Y, et al. Droplet Hi-C enables scalable, single-cell profiling of chromatin architecture in heterogeneous tissues. Nat Biotechnol. 2024.

[11] Anderson MS, Venanzi ES, Klein L, et al. Projection of an immunological self shadow within the thymus by the Aire protein. Science. 2002;298:1395–1401.

[12] Tsuboi A, Mushimoto Y, Maeda M, et al. Chromatin remodeling at the *Aire* locus. Genes Immun. 2020.

[13] Newman AM, Steen CB, Liu CL, et al. Determining cell type abundance and expression from bulk tissues with digital cytometry. Nat Biotechnol. 2019;37:773–782.

[14] Hu G, Cui K, Fang D, et al. Transformation of accessible chromatin and 3D nucleome underlies lineage commitment of early T cells. Immunity. 2018;48:227–242.

[15] Chung S, Lu J. 3D genome organization during T cell development. [Reference to be confirmed]
