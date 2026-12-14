#!/usr/bin/env bash
# T: W-net init x epoch_scale x projection for baptista / original_ism, p in {30, 50, 100}, 5 replicates (default variant shared with main; per-config table only, the ablation table comes from build_master).
# Runs the missing fits (cached fits and cohorts are reused), then validates the full
# grid and writes outputs/tables/ams/training_ablation{.csv,_reps.csv,_paired.csv,.json}.
#
#   bash experiments/run_ams_training_ablation.sh                 # full run
#   bash experiments/run_ams_training_ablation.sh --fast          # toy size (outputs/*/ams_fast)
#   bash experiments/run_ams_training_ablation.sh --method original_ism  # only one method of the grid
#   (the summarizer always validates the full grid and fails if fits are missing)
#
# Extra arguments go to scripts/run/run_ams.py (--fast also to the summarizer).
# JOBS (parallel workers, default 8) and THREADS (per worker, default 4) can be set in
# the environment; PYTHON selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
CONFIG=configs/ams/paper/training_ablation.yaml
FAST=""      # scalar, not an array: "${arr[@]}" of an empty array fails under set -u in bash < 4.4
[[ " $* " == *" --fast "* ]] && FAST=--fast
$PY scripts/run/run_ams.py --config "$CONFIG" --jobs "${JOBS:-8}" --threads "${THREADS:-4}" "$@"
$PY scripts/summarize/summarize_ams.py --config "$CONFIG" $FAST
