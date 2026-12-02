#!/usr/bin/env bash
# Re-fit every member of the v1 ensemble from the published inputs (configs/reproduction.json) and export
# configs/inference_refit_v1.json with models/refit-v1/.
#
#   python scripts/download_artifacts.py training training-40c     # 2022-2024 inputs + 40-county outages/radar/MCC
#   bash scripts/refit_v1.sh                                   # or: make refit
#
# Needs a CUDA GPU (the archived recipes fit on the GPU; about 6 GB of memory is enough), about 9 GB of RAM and
# 10 GB of disk under WORK. Every step writes a JSON receipt next to its output (rows, seconds, peak memory, SHA-256).
# A step whose output exists is skipped, so an interrupted run resumes; delete WORK to start again.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=${PY:-python}
WORK=${WORK:-data/refit}
TABLES=$WORK/tables
MODELS=$WORK/models/v1
mkdir -p "$TABLES" "$MODELS"

for year in 2022 2023 2024; do
  for table in task_a_main task_a_fullpath task_a_dropout task_a_sequence task_b_main task_b_sequence; do
    [ -f "$TABLES/${table}_${year}.json" ] && continue
    echo "table $table $year"
    "$PY" -m outage_forecast.training.ensemble table "$table" --year "$year" \
      --inputs "data/inputs/input_${year}_full" --training "data/training/training_${year}" --out "$TABLES" > /dev/null
  done
done

for member in task_a_joint_tree task_a_event_tree task_a_q95 task_a_no_weather task_a_no_history task_a_gru \
              task_b_joint_tree task_b_gru task_b_shared_ladder task_b_regional_ladder task_b_long_ladder \
              task_b_shared_level task_b_regional_level task_b_climatology; do
  [ -f "$MODELS/${member}.json" ] && continue
  echo "fit $member"
  "$PY" -m outage_forecast.training.ensemble fit "$member" --tables "$TABLES" --out "$MODELS" > /dev/null
done

"$PY" -m outage_forecast.training.ensemble export --models "$MODELS" \
  --out-models "${OUT_MODELS:-models/refit-v1}" --config "${OUT_CONFIG:-configs/inference_refit_v1.json}"
