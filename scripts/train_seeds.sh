#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
PYTHON_BIN="${PYTHON_BIN:-python}"
DETECTOR_CONFIG="${DETECTOR_CONFIG:-configs/detector/pi0_libero.yaml}"
PREDICTOR_CONFIG="${PREDICTOR_CONFIG:-configs/predictor/pi0_libero.yaml}"
SEEDS="${SEEDS:-0 1 2}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"

read -r -a seeds <<< "$SEEDS"
for index in "${!seeds[@]}"; do
  (( index % NNODES == NODE_RANK )) || continue
  seed="${seeds[$index]}"
  "$PYTHON_BIN" -m reap.train --config "$DETECTOR_CONFIG" --seed "$seed" "$@"
  detector_checkpoint="$("$PYTHON_BIN" -c 'import sys; from reap.run import load_run; print(load_run(sys.argv[1]).run_dir(int(sys.argv[2])) / "detector/best.pt")' "$DETECTOR_CONFIG" "$seed")"
  "$PYTHON_BIN" -m reap.train --config "$PREDICTOR_CONFIG" --seed "$seed" --detector-config "$DETECTOR_CONFIG" --detector-checkpoint "$detector_checkpoint" "$@"
  for config in "$DETECTOR_CONFIG" "$PREDICTOR_CONFIG"; do
    "$PYTHON_BIN" -m reap.evaluate --config "$config" --seed "$seed" --tag best --detector-config "$DETECTOR_CONFIG" --detector-checkpoint "$detector_checkpoint"
  done
  "$PYTHON_BIN" -m reap.report --config "$PREDICTOR_CONFIG" --seed "$seed" --tag best
done
