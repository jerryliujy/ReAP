#!/usr/bin/env bash
# Use FastWAM's RoboTwin evaluator/writer; environment and weights stay external.
set -euo pipefail

REAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${FASTWAM_ROOT:?Set FASTWAM_ROOT to the FastWAM checkout}"
: "${FASTWAM_CKPT:?Set FASTWAM_CKPT to the policy checkpoint}"
: "${FASTWAM_DATASET_STATS:?Set FASTWAM_DATASET_STATS to matching dataset statistics}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$FASTWAM_ROOT/third_party/RoboTwin}"
FASTWAM_ROOT="$(realpath "$FASTWAM_ROOT")"
ROBOTWIN_ROOT="$(realpath "$ROBOTWIN_ROOT")"
FASTWAM_CKPT="$(realpath "$FASTWAM_CKPT")"
FASTWAM_DATASET_STATS="$(realpath "$FASTWAM_DATASET_STATS")"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REAP_ROOT/rollouts/fastwam_robotwin}"
GPU="${GPU:-0}"
NUM_ROLLOUTS="${NUM_ROLLOUTS:-40}"
BASE_SEED="${BASE_SEED:-0}"
INSTRUCTION_TYPE="${INSTRUCTION_TYPE:-unseen}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"
TASKS="${TASKS:-handover_block hanging_mug move_stapler_pad open_microwave place_can_basket stack_bowls_three turn_switch pick_diverse_bottles}"

for required in "$FASTWAM_ROOT/experiments/robotwin/eval_robotwin_single.py" \
  "$ROBOTWIN_ROOT/script/rollout_writer.py" "$FASTWAM_CKPT" "$FASTWAM_DATASET_STATS"; do
  [[ -f "$required" ]] || { echo "Missing required file: $required" >&2; exit 2; }
done
[[ "$NUM_ROLLOUTS" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_ROLLOUTS must be positive" >&2; exit 2; }
[[ "$BASE_SEED" =~ ^[0-9]+$ ]] || { echo "BASE_SEED must be nonnegative" >&2; exit 2; }
[[ "$OVERWRITE" == 0 || "$OVERWRITE" == 1 ]] || { echo "OVERWRITE must be 0 or 1" >&2; exit 2; }
[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || { echo "DRY_RUN must be 0 or 1" >&2; exit 2; }
# The bundle never writes outside its own project tree.
OUTPUT_ROOT="$(realpath -m "$OUTPUT_ROOT")"
case "$OUTPUT_ROOT/" in
  "$REAP_ROOT/"*) ;;
  *) echo "OUTPUT_ROOT must be inside $REAP_ROOT" >&2; exit 2 ;;
esac

export TMPDIR="$REAP_ROOT/.cache/tmp"
export TORCH_EXTENSIONS_DIR="$REAP_ROOT/.cache/torch_extensions"
export WARP_CACHE_PATH="$REAP_ROOT/.cache/warp"
export MPLCONFIGDIR="$REAP_ROOT/.cache/matplotlib"
export XDG_CACHE_HOME="$REAP_ROOT/.cache/xdg"
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$WARP_CACHE_PATH" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
export PYTHONPATH="$FASTWAM_ROOT/src:$ROBOTWIN_ROOT:$ROBOTWIN_ROOT/policy:$ROBOTWIN_ROOT/description/utils${PYTHONPATH:+:$PYTHONPATH}"

read -r -a task_list <<< "$TASKS"
for index in "${!task_list[@]}"; do
  task="${task_list[$index]}"
  [[ "$task" =~ ^[a-zA-Z0-9_]+$ ]] || { echo "Invalid task name: $task" >&2; exit 2; }
  seed=$((BASE_SEED + index))
  destination="$OUTPUT_ROOT/$task/demo_randomized"
  if [[ -e "$destination" && "$OVERWRITE" != 1 ]]; then
    echo "Output exists: $destination (set OVERWRITE=1 to replace)" >&2
    exit 2
  fi
  command=(
    "$PYTHON_BIN" experiments/robotwin/eval_robotwin_single.py
    task=robotwin_uncond_3cam_384_1e-4
    "ckpt=$FASTWAM_CKPT" "gpu_id=$GPU" "seed=$seed"
    "EVALUATION.robotwin_root=$ROBOTWIN_ROOT"
    "EVALUATION.task_name=$task" EVALUATION.task_config=demo_randomized
    "EVALUATION.eval_num_episodes=$NUM_ROLLOUTS"
    "EVALUATION.instruction_type=$INSTRUCTION_TYPE"
    "EVALUATION.dataset_stats_path=$FASTWAM_DATASET_STATS"
    "EVALUATION.rollout_output_dir=$OUTPUT_ROOT"
    EVALUATION.rollout_repo_id=fastwam_robotwin_random_8tasks
    "EVALUATION.rollout_overwrite=$OVERWRITE"
    EVALUATION.skip_get_obs_within_replan=false
    "hydra.run.dir=$OUTPUT_ROOT/.hydra/$task"
  )
  printf '[collect] %s seed=%d output=%s\n' "$task" "$seed" "$destination"
  if [[ "$DRY_RUN" == 1 ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    (cd "$FASTWAM_ROOT" && "${command[@]}")
  fi
done
