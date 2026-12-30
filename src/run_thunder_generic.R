#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("Usage: Rscript run_thunder_generic.R <input.tsv> <output_H.tsv> <output_W.tsv> <K> [nrun]")
}
input_path <- args[1]
output_path <- args[2]
output_W_path <- args[3]
K <- as.integer(args[4])
nrun <- if (length(args) >= 5) as.integer(args[5]) else 10L

user_lib <- "/home/koki/R/x86_64-conda-linux-gnu-library/4.5"
.libPaths(c(user_lib, .libPaths()))
library(NMF)
library(thundeR)
library(dplyr)

cat("[load]", input_path, "\n")
raw_mix <- read.delim(input_path, check.names = FALSE)
cat("  ", nrow(raw_mix), "features x", ncol(raw_mix) - 2, "samples, K=", K, "nrun=", nrun, "\n")

mix_mat <- as.matrix(raw_mix[, 3:ncol(raw_mix)])
rs <- rowSums(mix_mat)
keep <- rs > 0
cat("  nonzero rows:", sum(keep), "\n")

cat("[Step 1] Initial NMF...\n")
t0 <- proc.time()
fit_init <- NMF::nmf(mix_mat[keep, ], rank = K, method = "brunet",
                      seed = "random", nrun = nrun, .pbackend = "seq")
elapsed <- (proc.time() - t0)[3]
cat("  Done in", round(elapsed / 60, 1), "min\n")

cat("[Step 2] Feature selection...\n")
subset_mix <- thundeR::subset_init_nmf(
  mix_mat[keep, ], fit_init,
  feature_name = raw_mix$feature_name[keep],
  contact_type = raw_mix$contact_type[keep]
)
cat("  Selected:", nrow(subset_mix), "/", sum(keep), "\n")

if (nrow(subset_mix) == 0) {
  cat("  WARNING: No features selected, using initial NMF\n")
  H_final <- coef(fit_init)
  W_final <- basis(fit_init)
  selected_features <- raw_mix$feature_name[keep]
} else {
  cat("[Step 3] Second NMF on selected features...\n")
  subset_mat <- as.matrix(subset_mix %>% select(-feature_name, -contact_type))

  t0 <- proc.time()
  fit_final <- NMF::nmf(subset_mat, rank = K, method = "brunet",
                         seed = "random", nrun = nrun, .pbackend = "seq")
  elapsed <- (proc.time() - t0)[3]
  cat("  Done in", round(elapsed / 60, 1), "min\n")

  H_final <- coef(fit_final)
  W_final <- basis(fit_final)
  selected_features <- subset_mix$feature_name
}

H_norm <- sweep(H_final, 2, colSums(H_final), "/")
write.table(t(H_norm), output_path, sep = "\t", quote = FALSE)

out_W <- data.frame(feature_name = selected_features, W_final)
write.table(out_W, output_W_path, sep = "\t", quote = FALSE, row.names = FALSE)

cat("[done]", output_path, output_W_path, "\n")
