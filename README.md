# PhysDual-Retinex
**Physics-Guided Dual-Domain Noise-Aware Network for Low-Light Image Enhancement**
HKUST(GZ) ROAS 5800 — Assignment 3
Student: Yafei ZHANG (ID 50064941)

---

## Key Claims

| Property | Value |
|---|---|
| Parameters (A3/A4 full) | 1.194 M |
| FLOPs @ 256×256 | 14.48 GFLOPs |
| Release weight (`checkpoints/best.pth`) | 4.65 MB (< 10 MB limit, A4 EMA) |
| LOL-v1 Results (A4, Standard) | **22.40 dB** PSNR / **0.825** SSIM / **0.143** LPIPS |
| LOL-v1 Results (A4, GT-mean) | **26.13 dB** PSNR / **0.844** SSIM |
| Training datasets | LOL-v1 (485 pairs) + DICM/LIME (74 unlabeled dark imgs) |
| Submission file | `50064941-Yafei-ZHANG-HW3.zip` |

---

## 0. Quickstart (clone → train)

Run these commands in order; each step prints its own verification.

```bash
git clone <this-repo-url> && cd PhysDual-Retinex
conda create -n physdual python=3.12 -y && conda activate physdual
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # GPU: use /whl/cu121
pip install -r requirements.txt
python tests/test_smoke.py                               # 7 checks, no data needed
python scripts/download_datasets.py --datasets lol_v1    # auto-download LOL-v1 (~300 MB)
python scripts/prepare_datasets.py --data-root data      # verify layout + train/test leakage
python train.py --config configs/base_lol_v1.yaml        # train (checkpoints/A3_lol_v1/)
```

> **Windows, if `conda activate` fails in your shell:** invoke the env's python
> directly instead, e.g. `D:\Anaconda\SetupLocation\envs\physdual\python.exe train.py --config configs/base_lol_v1.yaml`.
> Substitute that full path wherever the docs say `python`.

---

## 1. Environment Setup

### Step 1 — Create a dedicated conda environment (run once)

```bash
conda create -n physdual python=3.12 -y
conda activate physdual
```

> **Windows note:** if `conda activate` does not work in your shell, use the
> full path to the Python executable directly (see Step 3 below).

### Step 2 — Install PyTorch

**CPU-only (this dev machine, no GPU):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**GPU training (on the cluster — replace `cu121` with your CUDA version):**
```bash
# Check your CUDA version first: nvcc --version
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# Other options: cu118, cu124
```

### Step 3 — Install remaining dependencies

```bash
pip install PyYAML scipy scikit-image matplotlib tqdm thop lpips
```

Or, equivalently:
```bash
pip install -r requirements.txt
# (torch/torchvision must already be installed before running this)
```

### Step 4 — Verify the environment

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expected on CPU dev machine: `2.15.0+cpu False`
Expected on GPU cluster: `2.x.x+cuXXX True`

---

### Running commands in this environment

**Option A — activate conda env first (recommended on Linux/macOS cluster):**
```bash
conda activate physdual
cd /path/to/PhysDual-Retinex
python train.py --config configs/base_lol_v1.yaml
```

**Option B — full Python path (Windows, no conda activate in shell):**
```bash
cd C:\Users\Administrator\Desktop\ROAS5800\PhysDual-Retinex
D:\Anaconda\SetupLocation\envs\physdual\python.exe train.py --config configs/base_lol_v1.yaml
```

> All commands in the rest of this README use `python` for brevity.
> Substitute the full path above when needed on Windows.

---

## 2. Smoke Test (verify everything works before training)

```bash
python tests/test_smoke.py
```

Runs 7 checks (no real data needed, ~70 s on CPU / ~20 s on GPU):
1. Model complexity (Params + FLOPs for A0–A4)
2. Multi-resolution forward + backward (256², 400×600, 401×599)
3. AMP/FFT safety with non-power-of-2 sizes
4. 2-step synthetic training + checkpoint save + resume
5. eval.py + infer.py end-to-end
6. Architecture figure + LaTeX table export
7. Syntax check across all .py files

Expected output: `All 7 smoke tests PASSED.`

---

## 3. Quick Inference for TA

```bash
python infer.py \
  --input   demo_images/ \
  --weights checkpoints/best.pth \
  --output  outputs/ \
  --device  auto \
  --save-phys
```

`--device auto` selects CUDA → MPS → CPU automatically.
`--save-phys` saves additional physics visualisations (illumination map,
noise confidence map, pre-illuminated image) alongside the enhanced output.

The script reads the model architecture directly from the checkpoint, so
**no `--config` flag is needed** when using an official release weight.

---

## 4. Data Preparation

### Option A — automatic download (recommended)

```bash
python scripts/download_datasets.py                    # LOL-v1 + LOL-v2-real
# or just the core dataset for the main experiment:
python scripts/download_datasets.py --datasets lol_v1
```

Downloads from Google Drive (direct file IDs, no click-through needed),
extracts, and arranges everything into the layout below automatically.
Safe to re-run: already-downloaded datasets are skipped.

### Option B — manual download

Direct links (same files the script uses):

| Dataset | Google Drive | Baidu Pan |
|---|---|---|
| LOL-v1 (official) | [file `157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB`](https://drive.google.com/file/d/157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB/view) | [pan](https://pan.baidu.com/s/1ABMrDjBTeHIJGlOFIeP1IQ) code: acp3 |
| LOL-v2 real+syn (mirror) | [file `1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U`](https://drive.google.com/file/d/1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U/view) | [official source](https://github.com/flyywh/CVPR-2020-Semi-Low-Light): [pan](https://pan.baidu.com/s/1MNVwBVZI1ASglJwoZqj8MQ) code: odwa |

Original pages: LOL-v1 <https://daooshee.github.io/BMVC2018website/> ·
LOL-v2 <https://github.com/flyywh/CVPR-2020-Semi-Low-Light>

After downloading, place datasets under `data/` as follows:
```
data/
├── LOL-v1/
│   ├── our485/low/    (485 training images)
│   ├── our485/high/
│   ├── eval15/low/    (15 test images)
│   └── eval15/high/
└── LOL-v2-real/
    ├── Train/Low/     (689 training images)
    ├── Train/Normal/
    ├── Test/Low/      (100 test images)
    └── Test/Normal/
```

### Verify (both options)

Then verify (checks structure, image counts, and train/test data leakage):
```bash
python scripts/prepare_datasets.py --data-root data
```

---

## 5. Training

### Single GPU
```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/base_lol_v1.yaml
# or via helper script:
bash scripts/run_train_single.sh --config configs/base_lol_v1.yaml --gpu 0
```

### Multi-GPU DDP
```bash
bash scripts/run_train_ddp.sh --config configs/base_lol_v1.yaml --gpus 0,1
# internally runs: torchrun --nproc_per_node=2 train.py ...
```

### Resume from checkpoint
```bash
python train.py \
  --config configs/base_lol_v1.yaml \
  --resume checkpoints/A3_lol_v1/latest.pth
```

---

### Unified Experiment Archive (`checkpoints/`, `results/`, `logs/`)

All LOL-v1 ablation experiments (`A0`, `A1`, `A2`, `A3`, `A3_seed42`, `A4`) are
stored under a single consistent layout:
- `checkpoints/best.pth`: final release EMA weight (A4, 4.65 MB, used directly by `infer.py`)
- `checkpoints/ablation_*/`: per-experiment `best.pth`, `history.csv`, `config.yaml`, `environment.json`
- `results/ablation_*/`: per-experiment `summary.csv`, `per_image.csv`, `training_curves.png`, `images/`
- `results/ablation_summary.csv`: unified A0–A4 ablation summary table
- `logs/ablations/`: per-experiment console training logs

### Automatic training visualizations

After training finishes, `train.py` writes per-epoch metrics to the
experiment's `checkpoints/history.csv`, then produces `training_curves.png`,
`images/*_compare.png` (low light | enhanced | ground truth), `per_image.csv`
and `summary.csv` in the configured results directory using the best checkpoint.
In DDP mode only rank 0 generates these files. Use `--no-visualize` to skip the
post-training step; `--no-validate` only plots training curves. The plots can
also be regenerated without retraining:

```bash
python scripts/visualize_training.py --config configs/ablation_A4_semi.yaml
```

---

## 6. Evaluation

```bash
python eval.py \
  --config  configs/ablation_A4_semi.yaml \
  --weights checkpoints/best.pth \
  --output-dir results/eval_best \
  --save-images
```

Evaluate all baselines under a unified protocol:
```bash
python scripts/eval_all_baselines.py --config configs/base_lol_v1.yaml
# Results -> results/baselines_unified.csv
```

---

## 7. Ablation Studies

Run all five ablation configs, automatically distributed across available GPUs:
```bash
bash scripts/run_ablations_queue.sh \
  --gpus "0,1,2" \
  --configs \
    configs/ablation_A0_baseline.yaml \
    configs/ablation_A1_noise.yaml \
    configs/ablation_A2_freq.yaml \
    configs/ablation_A3_full.yaml \
    configs/ablation_A4_semi.yaml
```

With only 1 GPU, jobs queue automatically on GPU 0.

---

## 8. Export LaTeX Tables

After collecting results CSVs, regenerate the table .tex files for Overleaf:
```bash
python scripts/export_latex_tables.py
# Writes: overleaf/tables/baselines_unified.tex
#         overleaf/tables/ablation_summary.tex
```

---

## 9. Submission Packaging

```bash
python scripts/package_submission.py --output ../50064941-Yafei-ZHANG-HW3.zip
```

Excludes `data/`, `__pycache__/`, `.git/`, weights >10 MB.
Verifies the zip by extracting to a temp directory and checking key files.

---

## Directory Layout

```
PhysDual-Retinex/
├── checkpoints/      best.pth (4.65 MB A4 EMA release) + ablation_A0..A4/
├── configs/          YAML experiment configs (base + A0–A4 ablations)
├── demo_images/      3 sample LOL-v1 low-light images for quick TA inference
├── models/           PhysDualRetinex + baselines (ZeroDCE, SCI, Retinexformer)
├── losses/           PhysDualLoss (Charbonnier + freq + SSIM + noise + semi-sup)
├── datasets/         PairedDataset (LOL-v1/v2) + UnpairedDataset (DICM+LIME)
├── utils/            metrics, visualise, dist (DDP), seed
├── scripts/          training launchers, eval, dataset download, table export, packaging
├── tests/            test_smoke.py (7-item smoke test)
├── results/          ablation_summary.csv + ablation_A0..A4/ curves & comparisons
├── logs/             ablations/ training logs (A0–A4)
├── overleaf/         main.tex (2-page CVPR report) + figures/ + tables/ + report.pdf
├── train.py          training entry point
├── eval.py           evaluation entry point
├── infer.py          TA one-liner inference
├── requirements.txt
└── README.md         (this file)
```
