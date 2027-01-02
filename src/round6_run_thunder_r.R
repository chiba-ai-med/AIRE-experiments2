#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop("Usage: Rscript round6_run_thunder_r.R <input.tsv> <output_H.tsv> <output_W.tsv> <K> <nrun> [seed]")
}
input_path <- args[1]
output_path <- args[2]
output_W_path <- args[3]
K <- as.integer(args[4])
nrun <- as.integer(args[5])
rseed <- if (length(args) >= 6) as.integer(args[6]) else 42L

user_lib <- "/home/koki/R/x86_64-conda-linux-gnu-library/4.5"
.libPaths(c(user_lib, .libPaths()))
library(NMF)
library(thundeR)
library(dplyr)

set.seed(rseed)

cat("[load]", input_path, "\n")
raw_mix <- read.delim(input_path, check.names = FALSE)
cat("  ", nrow(raw_mix), "features x", ncol(raw_mix) - 2, "samples, K=", K,
    "nrun=", nrun, "seed=", rseed, "\n")

mix_mat <- as.matrix(raw_mix[, 3:ncol(raw_mix)])
rs <- rowSums(mix_mat)
keep <- rs > 0
cat("  nonzero rows:", sum(keep), "/", nrow(mix_mat), "\n")

cat("[Step 1] Initial NMF (nrun=", nrun, ")...\n")
t0 <- proc.time()
fit_init <- NMF::nmf(mix_mat[keep, ], rank = K, method = "brunet",
                      seed = rseed, nrun = nrun, .pbackend = "seq")
elapsed1 <- (proc.time() - t0)[3]
cat("  Done in", round(elapsed1 / 60, 1), "min\n")
cat("  NMF object class:", class(fit_init), "\n")
if (is(fit_init, "NMFfitX")) {
  cat("  Consensus NMF: nrun=", nrun(fit_init), "\n")
  cat("  Best fit residuals:", residuals(fit(fit_init)), "\n")
}

cat("[Step 2] Feature selection (subset_init_nmf)...\n")
t1 <- proc.time()
subset_mix <- thundeR::subset_init_nmf(
  mix_mat[keep, ], fit_init,
  feature_name = raw_mix$feature_name[keep],
  contact_type = raw_mix$contact_type[keep]
)
elapsed2 <- (proc.time() - t1)[3]
cat("  Selected:", nrow(subset_mix), "/", sum(keep), "features\n")
cat("  Feature selection took", round(elapsed2, 1), "s\n")

if (nrow(subset_mix) == 0) {
  cat("  ERROR: No features selected! Using initial NMF.\n")
  H_final <- coef(fit_init)
  W_final <- basis(fit_init)
  selected_features <- raw_mix$feature_name[keep]
} else {
  cat("[Step 3] Second NMF on selected features (nrun=", nrun, ")...\n")
  subset_mat <- as.matrix(subset_mix %>% select(-feature_name, -contact_type))

  t2 <- proc.time()
  fit_final <- NMF::nmf(subset_mat, rank = K, method = "brunet",
                         seed = rseed + 1L, nrun = nrun, .pbackend = "seq")
  elapsed3 <- (proc.time() - t2)[3]
  cat("  Done in", round(elapsed3 / 60, 1), "min\n")

  H_final <- coef(fit_final)
  W_final <- basis(fit_final)
  selected_features <- subset_mix$feature_name
}

H_norm <- sweep(H_final, 2, colSums(H_final), "/")
write.table(t(H_norm), output_path, sep = "\t", quote = FALSE)

out_W <- data.frame(feature_name = selected_features, W_final)
write.table(out_W, output_W_path, sep = "\t", quote = FALSE, row.names = FALSE)

cat("[done] H:", output_path, "W:", output_W_path, "\n")
