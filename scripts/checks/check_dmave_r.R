# Run the CRAN MAVE package (csMAVE) on a CSV case written by check_dmave_r.py.
# Usage: Rscript check_dmave_r.R <case_dir> <method> <max_dim> <screen|NA>
# Reads <case_dir>/x.csv, y.csv (no header); writes <case_dir>/r_dir_<d>.csv
# (p x d, dr$dir[[d]]) for d = 1..max_dim and r_time.txt.
# Library: refs/author_code/Rlib (R CMD INSTALL -l of MAVE_cran/MAVE.tar.gz).
args <- commandArgs(trailingOnly = TRUE)
lib <- Sys.getenv("MAVE_RLIB", "/homes2/xmeng/Causal-SRM/refs/author_code/Rlib")
.libPaths(c(lib, .libPaths()))
suppressMessages(library(MAVE))
case_dir <- args[1]; method <- args[2]; max_dim <- as.numeric(args[3])
x <- as.matrix(read.csv(file.path(case_dir, "x.csv"), header = FALSE))
y <- as.matrix(read.csv(file.path(case_dir, "y.csv"), header = FALSE))
screen <- if (length(args) >= 4 && args[4] != "NA") as.numeric(args[4]) else ceiling(nrow(x) / log(nrow(x)))
t0 <- proc.time()[["elapsed"]]
dr <- mave.compute(x, y, method = method, max.dim = max_dim, screen = screen)
el <- proc.time()[["elapsed"]] - t0
for (d in seq_len(dr$max.dim)) {
  write.table(dr$dir[[d]], file.path(case_dir, sprintf("r_dir_%d.csv", d)),
              sep = ",", row.names = FALSE, col.names = FALSE)
}
writeLines(sprintf("%.6f", el), file.path(case_dir, "r_time.txt"))
