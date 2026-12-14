#!/usr/bin/env bash
# AMS round 2 (refs/notes/ams_round2_brief.md): every experiment of
# configs/ams/paper/suite.yaml (main + 5 punchlines + training ablation) as ONE
# deduplicated run (each (fit_hash, seed) is fitted once, cached fits and cohorts are
# reused), then the validated master results and per-experiment tables:
#   <tables_root>/round2/master_results.csv, master_membership.csv, master_settings.json,
#   master_histories.jsonl, master.json, <experiment>_summary.csv, <experiment>_paired.csv
#   (training_ablation_summary.csv: the W-net ablation table).
#
#   bash experiments/run_ams_round2.sh                 # full run (outputs/tables/ams/round2)
#   bash experiments/run_ams_round2.sh --fast          # toy size (outputs/tables/ams_fast/round2)
#   bash experiments/run_ams_round2.sh --p 30 50       # run a subset (build_master then
#                                                      #   fails unless the grid is complete;
#                                                      #   pass ALLOW_PARTIAL=1 for labelled
#                                                      #   partial tables in round2/partial/)
#
# Extra arguments go to scripts/run/run_ams.py (--fast also to build_master).
# JOBS (parallel workers, default 8) and THREADS (per worker, default 4) can be set in
# the environment; PYTHON selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
SUITE=configs/ams/paper/suite.yaml
FAST=""      # scalar, not an array: "${arr[@]}" of an empty array fails under set -u in bash < 4.4
[[ " $* " == *" --fast "* ]] && FAST=--fast
PARTIAL=""
[[ -n "${ALLOW_PARTIAL:-}" ]] && PARTIAL=--allow-partial
$PY scripts/run/run_ams.py --suite "$SUITE" --jobs "${JOBS:-8}" --threads "${THREADS:-4}" "$@"
$PY scripts/summarize/build_master.py --suite "$SUITE" $FAST $PARTIAL
