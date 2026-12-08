#!/usr/bin/env bash
# Collect RoboTwin Pi0.5 rollouts with the externally installed policy.
set -euo pipefail

REAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${ROBOTWIN_ROOT:?Set ROBOTWIN_ROOT to the RoboTwin checkout}"
: "${MODEL_NAME:?Set MODEL_NAME to the Pi0.5 checkpoint experiment name}"
: "${TASKS:?Set TASKS to a space-separated list of RoboTwin tasks}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PI05_ROOT="${PI05_ROOT:-$ROBOTWIN_ROOT/policy/pi05}"
CUROBO_ROOT="${CUROBO_ROOT:-}"
TRAIN_CONFIG_NAME="${TRAIN_CONFIG_NAME:-pi05_aloha_full_base}"
CHECKPOINT_ID="${CHECKPOINT_ID:-40000}"
TASK_CONFIG="${TASK_CONFIG:-aloha-agilex_clean_50}"
OUTPUT_DIR="${OUTPUT_DIR:-$REAP_ROOT/rollouts/pi05_robotwin}"
REPO_ID="${REPO_ID:-pi05_robotwin_rollouts}"
NUM_ROLLOUTS_PER_TASK="${NUM_ROLLOUTS_PER_TASK:-40}"
SEED="${SEED:-0}"
GPU="${GPU:-0}"

[[ -f "$ROBOTWIN_ROOT/task_config/$TASK_CONFIG.yml" ]] || { echo "Missing RoboTwin task config" >&2; exit 2; }
[[ -f "$PI05_ROOT/deploy_policy.py" ]] || { echo "Missing Pi0.5 policy code" >&2; exit 2; }
OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"
case "$OUTPUT_DIR/" in
  "$REAP_ROOT/"*) ;;
  *) echo "OUTPUT_DIR must be inside $REAP_ROOT" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$GPU"
export USE_TF=0
export TRANSFORMERS_NO_TF=1
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.4}"
export TMPDIR="$REAP_ROOT/.cache/tmp"
export TORCH_EXTENSIONS_DIR="$REAP_ROOT/.cache/torch_extensions"
export XDG_CACHE_HOME="$REAP_ROOT/.cache/xdg"
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME"
export PYTHONPATH="$ROBOTWIN_ROOT:$ROBOTWIN_ROOT/policy:$ROBOTWIN_ROOT/description/utils:$PI05_ROOT/src:$PI05_ROOT/packages/openpi-client/src${CUROBO_ROOT:+:$CUROBO_ROOT/src}${PYTHONPATH:+:$PYTHONPATH}"

task_args=()
for task in $TASKS; do
  [[ "$task" =~ ^[a-zA-Z0-9_]+$ ]] || { echo "Invalid task name: $task" >&2; exit 2; }
  task_args+=(--task "$task")
done
exec "$PYTHON_BIN" "$REAP_ROOT/examples/robotwin/collect_pi05.py" \
  --robotwin-root "$ROBOTWIN_ROOT" "${task_args[@]}" \
  --task-config "$TASK_CONFIG" --train-config-name "$TRAIN_CONFIG_NAME" \
  --model-name "$MODEL_NAME" --checkpoint-id "$CHECKPOINT_ID" \
  --output-dir "$OUTPUT_DIR" --repo-id "$REPO_ID" \
  --num-rollouts-per-task "$NUM_ROLLOUTS_PER_TASK" --seed "$SEED" \
  "$@"
