#!/usr/bin/env bash
# Single-GPU training launcher
# Usage: bash scripts/run_train_single.sh --config configs/ablation_A4_semi.yaml [--gpu 0] [--resume PATH]
set -euo pipefail

CONFIG=""
RESUME=""
GPU=0

while [[ $# -gt 0 ]]; do
  case $1 in
    --config)   CONFIG="$2"; shift 2 ;;
    --resume)   RESUME="--resume $2"; shift 2 ;;
    --gpu)      GPU="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

[[ -z "$CONFIG" ]] && { echo "Usage: $0 --config CONFIG [--resume PATH] [--gpu N]"; exit 1; }

echo "▶ Single-GPU training on GPU $GPU"
echo "  Config: $CONFIG"

CUDA_VISIBLE_DEVICES=$GPU python train.py --config "$CONFIG" $RESUME
