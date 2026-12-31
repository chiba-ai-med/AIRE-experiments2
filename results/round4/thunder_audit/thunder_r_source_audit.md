# THUNDER R Source Code Audit (Round 4)

## Package: thundeR v0.0.6

### Key Functions

#### `nmf_fit(mixture, n_cell_types, itter=200)`
- Calls `NMF::nmf(mixture, rank=n_cell_types, method="brunet", seed="random", nrun=itter)`
- **CRITICAL**: `itter` parameter is `nrun` (number of random restarts), NOT max iterations
- Default `itter=200` means 200 random restarts (consensus NMF)
- NMF package's "brunet" method = KL-divergence multiplicative updates
- Max iterations for each restart: NMF package default (not controlled by thundeR)

#### `mutate_basis_matrix(nmf_obj, feature_name, contact_type)`
- Extracts basis matrix W from NMF fit
- Computes per-feature:
  - `std_dev = sd(c_across(celltype columns))` — R's `sd()` = sample SD (ddof=1)
  - `feature_score = featureScore(nmf_obj)` — from NMF package

#### `subset_init_nmf(mixture_data, nmf_obj, feature_name, contact_type)`
- Feature selection logic:
  - **Intra-chromosomal**: `feature_score > median(feature_score) + 3 * mad(feature_score) | round(feature_score, 10) == 1`
    - R's `mad()` = `1.4826 * median(|x - median(x)|)` by default
  - **Inter-chromosomal**: `feature_score > mean(feature_score) + 3 * sd(feature_score) | round(feature_score, 10) == 1 | std_dev > mean(std_dev) + 3 * sd(std_dev)`
    - R's `sd()` = sample SD (ddof=1)

#### `NMF::featureScore(object, method="kim")`
- Kim & Park specificity score:
  - `p_i = |g| / sum(|g|)` per feature row
  - `score = 1 + sum(p_i * log2(p_i)) / log2(K)`
- **Zero-row handling**: Returns NaN (not 0 or 1) when sum(g)==0
  - Our Python fix returns 0 for zero rows, which is more conservative

### Python Reimplementation Bug Summary

| Bug | Python (before fix) | R (ground truth) | Fixed |
|-----|-------------------|-----------------|-------|
| MAD constant | Missing ×1.4826 | `mad()` includes 1.4826 | ✓ |
| SD ddof | `np.std()` ddof=0 | `sd()` ddof=1 | ✓ |
| Zero-row score | Returns 1 (most specific) | Returns NaN | ✓ (returns 0) |
| nrun confusion | nrun=1 in Round 3 | Default nrun=200 | Fixed in Round 4 |

### THUNDER Pipeline Architecture (from R source)

```
Input → filter zero-row features →
  Stage 1: NMF::nmf(brunet, nrun=200) →
  mutate_basis_matrix (W → feature_score + std_dev) →
  subset_init_nmf (intra: MAD threshold, inter: SD threshold) →
  Stage 2: NMF::nmf(brunet, nrun=200) on selected features →
  get_props (column-normalize H)
```

### Key Differences: THUNDER vs RIPHAMMER

| Aspect | THUNDER | RIPHAMMER |
|--------|---------|-----------|
| NMF loss | KL-divergence (Brunet) | Frobenius (default) or KL |
| Distance bands | No (flat matrix) | Yes (per-band L1 normalization) |
| Feature selection | entropy + MAD/SD threshold | entropy + per-band top-fraction |
| Restarts | 200 (consensus NMF) | 1 (default) |
| FS threshold | Adaptive (median + 3*MAD) | Fixed fraction (e.g., 30%) |
| Stage 2 init | Random | Random or warm start |
