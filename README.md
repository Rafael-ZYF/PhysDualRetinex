# PhysDual-Retinex

**Physics-Guided Dual-Domain Noise-Aware Network for Low-Light Image Enhancement**  
HKUST(GZ) ROAS 5800 — Assignment 3  
Student: Yafei ZHANG (ID: 50064941)

---

## Overview & Key Results

| Property | Value |
|---|---|
| Parameters (A3 / A4 full) | 1.19M (`1.194M`) |
| FLOPs @ 256×256 | 14.48 GFLOPs |
| Release weights (`checkpoints/best.pth`) | 4.65 MB (A4 EMA, < 10 MB limit) |
| LOL-v1 Standard (`eval15`) | **22.40 dB** PSNR / **0.825** SSIM / **0.143** LPIPS |
| LOL-v1 GT-mean (`eval15`) | **26.13 dB** PSNR / **0.844** SSIM |
| Training data | LOL-v1 (485 paired) + DICM & LIME (74 unlabeled dark images) |
| Final 2-page report | `50064941-Yafei-ZHANG-HW3.pdf` (submitted alongside the code zip) / [`overleaf/report.pdf`](overleaf/report.pdf) (on GitHub) |
| Full GitHub repository | <https://github.com/Rafael-ZYF/PhysDualRetinex> |

---

## 1. Quick Verification for TA (No Dataset Download Required)

Both the submitted zip (`50064941-Yafei-ZHANG-HW3.zip`) and the GitHub repository include the release checkpoint (`checkpoints/best.pth`) and three sample low-light images (`demo_images/`). You can verify inference and the full codebase in under 2 minutes without downloading any dataset:

```bash
# 1. Enter project directory
#    Option A — from the submitted zip:
unzip 50064941-Yafei-ZHANG-HW3.zip
cd 50064941-Yafei-ZHANG-HW3
#    Option B — or clone the full GitHub repository:
# git clone https://github.com/Rafael-ZYF/PhysDualRetinex.git && cd PhysDualRetinex

# 2. Create environment & install dependencies (see Section 2 for GPU/CPU wheel)
conda create -n physdual python=3.12 -y && conda activate physdual
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # CPU-only: use /whl/cpu
pip install -r requirements.txt

# 3. Run inference on sample low-light images (or replace --input with any image or folder)
python infer.py \
  --input   demo_images/ \
  --weights checkpoints/best.pth \
  --output  outputs/ \
  --device  auto \
  --save-phys

# 4. Run 7-item end-to-end smoke test (no real dataset required)
python tests/test_smoke.py
```

**How to verify on your own test images:**
- Replace `--input demo_images/` with a single image file (e.g., `--input /path/to/dark.png`) or a directory of images (`--input /path/to/test_folder/`). Supported formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`, arbitrary image resolutions (including odd/non-power-of-two sizes).
- `infer.py` loads `checkpoints/best.pth` with `missing=0, unexpected=0`, automatically selects `cuda → mps → cpu`, and reads the model configuration directly from the checkpoint (**no `--config` flag needed**).
- Outputs written to `outputs/`:
  - `*_enhanced.png`: enhanced RGB image
  - `*_compare.png`: side-by-side low-light vs. enhanced comparison
  - `phys_vis/*_phys.png`: physics maps (illumination gain $\bar{L}$, noise confidence $M_N$, pre-illuminated $I_{\mathrm{lu}}$)
  - `infer_meta.json`: device info, parameter count, and per-image runtime
- `tests/test_smoke.py` runs 7 automated checks (~20 s on GPU / ~90 s on CPU): A0–A4 parameter & FLOPs checks, multi-resolution forward/backward (`256²`, `400×600`, odd `401×599`), AMP/FP32 FFT safety, 2-step A3/A4 synthetic training + checkpoint resume, `eval.py` + `infer.py` end-to-end, visualization/table export, and static syntax checks. Expected final line: `All 7 smoke tests PASSED.`

---

## 2. Environment Setup

### Step 1 — Create Conda Environment

```bash
conda create -n physdual python=3.12 -y
conda activate physdual
```

### Step 2 — Install PyTorch

Choose the wheel matching your hardware (check CUDA version via `nvcc --version`):

```bash
# CUDA 12.1 (recommended for NVIDIA GPUs; other options: cu118, cu124)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU-only fallback
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Step 3 — Install Project Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Verify Installation

```bash
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

---

## 3. Dataset Preparation (Required Only for Full Evaluation / Training)

> **Note:** The 74 disjoint unlabeled dark images from DICM and LIME (`data/unlabeled_dark/`) used to retrain the semi-supervised **A4** model are pre-bundled in the [GitHub repository](https://github.com/Rafael-ZYF/PhysDualRetinex) (omitted from the email zip to keep attachment size compact). For full `eval15` evaluation of `checkpoints/best.pth` or retraining supervised variants A0–A3, only **LOL-v1** is needed.

### Option A — Automatic Download (Recommended)

```bash
python scripts/download_datasets.py --datasets lol_v1
```

Downloads LOL-v1 (~300 MB) from Google Drive via `gdown`, extracts it into `data/LOL-v1/`, and skips automatically if already present.

### Option B — Manual Download

| Dataset | Google Drive | Baidu Pan |
|---|---|---|
| LOL-v1 (official) | [Google Drive](https://drive.google.com/file/d/157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB/view) | [Baidu Pan](https://pan.baidu.com/s/1ABMrDjBTeHIJGlOFIeP1IQ) (code: `acp3`) |

Original dataset page: <https://daooshee.github.io/BMVC2018website/>

Place the extracted files under `data/`:
```
data/
├── LOL-v1/
│   ├── our485/low/       # 485 training low-light images
│   ├── our485/high/      # 485 training normal-light references
│   ├── eval15/low/       # 15 test low-light images
│   └── eval15/high/      # 15 test normal-light references
└── unlabeled_dark/       # 74 disjoint DICM + LIME dark images (pre-bundled in repo)
```

### Verify Layout & Zero Leakage

```bash
python scripts/prepare_datasets.py --data-root data
```

---

## 4. Evaluation on LOL-v1 (`eval15`)

After preparing `data/LOL-v1/`, a single command reproduces **both** the Standard (`22.40 dB PSNR / 0.825 SSIM / 0.143 LPIPS`) and GT-mean (`26.13 dB PSNR / 0.844 SSIM`) metrics reported in Table 1 & Table 2:

```bash
python eval.py \
  --config     configs/ablation_A4_semi.yaml \
  --weights    checkpoints/best.pth \
  --output-dir results/eval_best \
  --save-images
```

It prints both protocols to the console and saves `summary.csv`, `per_image.csv`, and side-by-side comparison images under `results/eval_best/`.

To evaluate any individual ablation checkpoint (`A0`–`A4`), pass its matching config and weight, e.g.:
```bash
python eval.py \
  --config  configs/ablation_A2_freq.yaml \
  --weights checkpoints/ablation_A2/best.pth
```

> **Note on baselines:** In the paper (Table 1), baseline metrics (Zero-DCE, SCI, RetinexNet, EnlightenGAN, KinD, Retinexformer) are reported literature values. If you download third-party baseline checkpoints into `checkpoints/`, `scripts/eval_all_baselines.py` can also evaluate Zero-DCE, SCI, and Retinexformer under the unified harness.

---

## 5. Training & Ablation Reproduction

### Train Final Model (A4: Dual-Domain + Noise Branch + Semi-Supervised)

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/ablation_A4_semi.yaml

# Or via launcher script
bash scripts/run_train_single.sh --config configs/ablation_A4_semi.yaml --gpu 0

# Multi-GPU DDP
bash scripts/run_train_ddp.sh --config configs/ablation_A4_semi.yaml --gpus 0,1

# Resume an interrupted run
python train.py \
  --config configs/ablation_A4_semi.yaml \
  --resume checkpoints/ablation_A4/latest.pth
```

### Run All Five Ablations (A0–A4)

```bash
bash scripts/run_ablations_queue.sh \
  --gpus "0" \
  --configs \
    configs/ablation_A0_baseline.yaml \
    configs/ablation_A1_noise.yaml \
    configs/ablation_A2_freq.yaml \
    configs/ablation_A3_full.yaml \
    configs/ablation_A4_semi.yaml
```

For multiple GPUs, pass e.g. `--gpus "0,1,2"`.

### Training Visualizations

`train.py` automatically logs epoch metrics to `history.csv` and generates `training_curves.png`, `images/*_compare.png`, `per_image.csv`, and `summary.csv` at the end of training. To regenerate plots without retraining:

```bash
python scripts/visualize_training.py --config configs/ablation_A4_semi.yaml
```

---

## 6. Archived Results & Report (GitHub Repository)

All RTX 4090 ablation results (`A0`, `A1`, `A2`, `A3`, `A3_seed42`, `A4`) and the compiled 2-page report are archived in the [GitHub repository](https://github.com/Rafael-ZYF/PhysDualRetinex) (excluded from the email code zip to keep the submission compact and code-only):

- **Summary CSV:** [`results/ablation_summary.csv`](results/ablation_summary.csv)
- **Per-ablation checkpoints:** `checkpoints/ablation_*/best.pth` (`history.csv`, `config.yaml`, `environment.json`)
- **Per-ablation results:** `results/ablation_*/` (`summary.csv`, `per_image.csv`, `training_curves.png`, 15 comparison images)
- **Training logs:** `logs/ablations/`
- **2-page CVPR-style report:** [`overleaf/report.pdf`](overleaf/report.pdf) (LaTeX source in `overleaf/main.tex`, vector figures in `overleaf/figures/`, tables in `overleaf/tables/`)

To regenerate LaTeX tables from `results/` CSVs:
```bash
python scripts/export_latex_tables.py
```

---

## 7. Repository Structure

> Items marked *(GitHub only)* are archived on GitHub and intentionally omitted from the email code zip (`50064941-Yafei-ZHANG-HW3.zip`).

```
PhysDualRetinex/
├── checkpoints/        best.pth (4.65 MB A4 EMA release) + ablation_A0..A4/ (GitHub only)
├── configs/            YAML experiment configs (base_lol_v1 + ablation A0–A4)
├── data/
│   └── unlabeled_dark/ 74 disjoint DICM + LIME dark images (GitHub only; for A4 retraining)
├── demo_images/        3 sample LOL-v1 low-light images for quick TA inference
├── models/             PhysDualRetinex (PhysEstimator, INDDBlock) + baseline implementations
├── losses/             PhysDualLoss (Charbonnier, FP32 spectral, SSIM, noise, TV, semi-sup)
├── datasets/           PairedDataset (LOL-v1) + UnpairedDataset (DICM & LIME)
├── utils/              metrics (PSNR/SSIM/LPIPS), visualization, DDP utilities, seeding
├── scripts/            dataset download/check, training launchers, visualization, table export
├── tests/              test_smoke.py (7 checks) + test_training_visualization.py
├── results/            ablation_summary.csv + ablation_A0..A4/ (GitHub only)
├── logs/               ablations/ training logs A0–A4 + A3_seed42 (GitHub only)
├── overleaf/           main.tex + figures/ + tables/ + report.pdf (GitHub only; PDF submitted separately)
├── docs/               Chinese project walkthrough document (GitHub only)
├── train.py            training entry point (single-GPU / DDP / AMP / EMA)
├── eval.py             evaluation entry point (Standard & GT-mean metrics)
├── infer.py            TA quick inference & physics visualization script
├── requirements.txt    Python dependencies
└── README.md           this file
```
