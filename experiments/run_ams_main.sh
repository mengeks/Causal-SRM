#!/usr/bin/env bash
# Main AMS experiment: all methods x reference {oracle_marginal, external, gaussian} x n in {1000, 2000}, replicates 1-20 (p = 30).
# Runs the missing fits (cached fits and cohorts are reused), then validates the full
# grid and writes outputs/tables/ams/main{.csv,_reps.csv,_paired.csv,.json}.
#
#   bash experiments/run_ams_main.sh                 # full run
#   bash experiments/run_ams_main.sh --fast          # toy size (outputs/*/ams_fast)
#   bash experiments/run_ams_main.sh --method original_ism  # only one method of the grid
#   (the summarizer always validates the full grid and fails if fits are missing)
#
# Extra arguments go to scripts/run/run_ams.py (--fast also to the summarizer).
# JOBS (parallel workers, default 8) and THREADS (per worker, default 4) can be set in
# the environment; PYTHON selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
CONFIG=configs/ams/paper/main.yaml
FAST=""      # scalar, not an array: "${arr[@]}" of an empty array fails under set -u in bash < 4.4
[[ " $* " == *" --fast "* ]] && FAST=--fast
$PY scripts/run/run_ams.py --config "$CONFIG" --jobs "${JOBS:-8}" --threads "${THREADS:-4}" "$@"
$PY scripts/summarize/summarize_ams.py --config "$CONFIG" $FAST
