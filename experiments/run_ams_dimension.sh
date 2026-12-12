#!/usr/bin/env bash
# Dimension sweep: the main experiment at p in {30, 50, 100} (main.yaml is p = 30,
# dimension_p50.yaml and dimension_p100.yaml change only dgp.p). Runs the missing fits
# of each config, validates each grid, then stacks the summaries into
# outputs/tables/ams/dimension{.csv,_reps.csv,.json}.
#
#   bash experiments/run_ams_dimension.sh            # full run (includes main.yaml)
#   bash experiments/run_ams_dimension.sh --fast     # toy size (fast.yaml sets p = 10
#                                                    #   for all three: smoke test only)
#
# Extra arguments go to scripts/run/run_ams.py. JOBS / THREADS / PYTHON as in
# run_ams_main.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
CONFIGS=(configs/ams/paper/main.yaml configs/ams/paper/dimension_p50.yaml
         configs/ams/paper/dimension_p100.yaml)
FAST=""
[[ " $* " == *" --fast "* ]] && FAST=--fast
for c in "${CONFIGS[@]}"; do
  $PY scripts/run/run_ams.py --config "$c" --jobs "${JOBS:-8}" --threads "${THREADS:-4}" "$@"
  $PY scripts/summarize/summarize_ams.py --config "$c" $FAST
done
[[ -n "$FAST" ]] && { echo "fast mode: p is 10 in every config, not combining"; exit 0; }
$PY scripts/summarize/combine_ams.py --name dimension --config "${CONFIGS[@]}"
