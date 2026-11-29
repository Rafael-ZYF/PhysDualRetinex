#!/usr/bin/env bash
# Flexible GPU task pool: assigns ablation configs to available GPUs and runs them in parallel.
# Usage: bash scripts/run_ablations_queue.sh --gpus "0,1,2" --configs ablation_A0_baseline.yaml ...
# If more configs than GPUs, waits for a GPU to free up before submitting the next job.
set -euo pipefail

GPUS=""
CONFIGS=()
RESUME=""
LOG_DIR="logs/ablations"

while [[ $# -gt 0 ]]; do
  case $1 in
    --gpus)    GPUS="$2"; shift 2 ;;
    --configs) shift; while [[ $# -gt 0 && "$1" != --* ]]; do CONFIGS+=("$1"); shift; done ;;
    --resume)  RESUME="--resume $2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

[[ -z "$GPUS" ]]           && { echo "Usage: $0 --gpus GPU_LIST --configs CONFIG_FILES..."; exit 1; }
[[ ${#CONFIGS[@]} -eq 0 ]] && { echo "No configs specified. Use --configs configs/ablation_A0_baseline.yaml ..."; exit 1; }

# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPUS"
NUM_GPUS=${#GPU_ARRAY[@]}

mkdir -p "$LOG_DIR"

echo "▶ Ablation queue: ${#CONFIGS[@]} jobs on ${NUM_GPUS} GPU(s): $GPUS"
echo "  Log dir: $LOG_DIR"

# PID -> GPU mapping
declare -A GPU_PID   # GPU_ID -> current PID (or empty)

get_free_gpu() {
  for gpu in "${GPU_ARRAY[@]}"; do
    pid="${GPU_PID[$gpu]:-}"
    if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
      GPU_PID[$gpu]=""
      echo "$gpu"; return 0
    fi
  done
  echo ""; return 1
}

wait_for_free_gpu() {
  while true; do
    gpu=$(get_free_gpu)
    [[ -n "$gpu" ]] && { echo "$gpu"; return 0; }
    sleep 5
  done
}

for cfg in "${CONFIGS[@]}"; do
  gpu=$(wait_for_free_gpu)
  cfg_base=$(basename "$cfg" .yaml)
  log_file="$LOG_DIR/${cfg_base}_gpu${gpu}.log"
  echo "  -> Launching $cfg_base on GPU $gpu  (log: $log_file)"
  CUDA_VISIBLE_DEVICES=$gpu python train.py --config "$cfg" $RESUME > "$log_file" 2>&1 &
  GPU_PID[$gpu]=$!
done

echo "▶ All jobs submitted. Waiting for completion..."
wait
echo "Done. All ablation jobs finished. Logs in $LOG_DIR"
