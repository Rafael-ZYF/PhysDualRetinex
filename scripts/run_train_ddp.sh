#!/usr/bin/env bash
# Multi-GPU DDP training launcher
# Usage: bash scripts/run_train_ddp.sh --config configs/ablation_A4_semi.yaml --gpus 0,1
set -euo pipefail

CONFIG=""
RESUME=""
GPUS="0"

while [[ $# -gt 0 ]]; do
  case $1 in
    --config)  CONFIG="$2"; shift 2 ;;
    --resume)  RESUME="--resume $2"; shift 2 ;;
    --gpus)    GPUS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

[[ -z "$CONFIG" ]] && { echo "Usage: $0 --config CONFIG [--gpus GPU_IDS] [--resume PATH]"; exit 1; }

# Count GPUs
NPROC=$(echo "$GPUS" | tr ',' '
' | wc -l | tr -d ' ')
echo "▶ DDP training on $NPROC GPU(s): $GPUS"
echo "  Config: $CONFIG"

CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=$NPROC train.py \
  --config "$CONFIG" $RESUME
