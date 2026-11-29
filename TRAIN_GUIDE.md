# PhysDual-Retinex Training Guide
(Internal operational guide — 2026-11-28)

## Step 0: Environment Setup
```bash
pip install -r requirements.txt
python utils/seed.py  # or: python -c "from utils.seed import export_environment; export_environment('environment.json')"
```

## Step 1: Data Preparation
```bash
python scripts/prepare_datasets.py --data-root data
```
Expected: LOL-v1 (485 train / 15 test), LOL-v2-real (689 train / 100 test)
- Download LOL-v1: https://daooshee.github.io/BMVC2018website/
- Download LOL-v2: https://github.com/flyywh/CVPR-2020-Semi-Low-Light

## Step 2: Baseline Evaluation (before training Ours)
```bash
# Download official weights for Zero-DCE, SCI, Retinexformer into checkpoints/
python scripts/eval_all_baselines.py --config configs/base_lol_v1.yaml
# Results -> results/baselines_unified.csv
```

## Step 3A: Single-GPU Training (1 GPU available)
```bash
# Main model (LOL-v1):
bash scripts/run_train_single.sh --config configs/base_lol_v1.yaml --gpu 0
# Main model (LOL-v2-real):
bash scripts/run_train_single.sh --config configs/base_lol_v2_real.yaml --gpu 0
```

## Step 3B: Multi-GPU Training (N GPUs available)
```bash
bash scripts/run_train_ddp.sh --config configs/base_lol_v1.yaml --gpus 0,1
```

## Step 4: Ablation Studies
```bash
# If 5 GPUs available (run all in parallel):
bash scripts/run_ablations_queue.sh \
  --gpus "0,1,2,3,4" \
  --configs configs/ablation_A0_baseline.yaml \
           configs/ablation_A1_noise.yaml \
           configs/ablation_A2_freq.yaml \
           configs/ablation_A3_full.yaml \
           configs/ablation_A4_semi.yaml

# If 2 GPUs: same command, jobs queue automatically
bash scripts/run_ablations_queue.sh --gpus "0,1" --configs \
  configs/ablation_A0_baseline.yaml \
  configs/ablation_A1_noise.yaml \
  configs/ablation_A2_freq.yaml \
  configs/ablation_A3_full.yaml \
  configs/ablation_A4_semi.yaml

# If 1 GPU:
for cfg in configs/ablation_A{0,1,2,3,4}*.yaml; do
  bash scripts/run_train_single.sh --config $cfg --gpu 0
done
```

## Step 5: Resume If Interrupted
```bash
bash scripts/run_train_single.sh \
  --config configs/base_lol_v1.yaml \
  --resume checkpoints/A3_lol_v1/latest.pth
```

## Step 6: Evaluation
```bash
python eval.py --config configs/base_lol_v1.yaml \
               --weights checkpoints/A3_lol_v1/best.pth \
               --save-images --output-dir results/A3_lol_v1_vis

# Collect ablation summary:
python eval.py --config configs/ablation_A0_baseline.yaml --weights checkpoints/ablation_A0/best.pth
# ... repeat for A1-A4
```

## Step 7: Downstream Detection (optional)
```bash
python scripts/eval_downstream_yolo.py \
  --input-dir data/ExDark/low \
  --weights checkpoints/A3_lol_v1/best.pth
```

## Step 8: Export LaTeX Tables
```bash
python scripts/export_latex_tables.py
# Overwrites overleaf/tables/ with real numbers
```

## Step 9: Compile Report
```
Upload overleaf/ to Overleaf -> compile -> download report.pdf
Verify: exactly 2 pages
```

## Step 10: Package Submission
```bash
cd PhysDual-Retinex
python scripts/package_submission.py --output ../50064941-Yafei-ZHANG-HW3.zip
# Check: zip contains train.py, best.pth (<10MB), README, report PDF
```
