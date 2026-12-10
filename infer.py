#!/usr/bin/env python3
"""
PhysDual-Retinex -- TA Verification Script (infer.py)
Loads weights, enhances images in --input dir, saves results to --output dir.
Prints per-image latency and device info. Zero external dependencies beyond requirements.txt.

Usage:
  python infer.py --input demo_images/ --weights checkpoints/best.pth --output outputs/
  python infer.py --input demo_images/ --weights checkpoints/best.pth --output outputs/ \\
                  --device auto --save-phys
  python infer.py --input demo_images/ --device cpu --save-phys   # no weights -> random init demo
"""
import os, sys, argparse, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from PIL import Image

from models import build_model
from utils.visualize import save_comparison, save_phys_intermediates, tensor_to_numpy
from utils.seed import set_seed


# ---------------------------------------------------------------------------
# Default config for inference (A3 full model — keep in sync with configs/)
# ---------------------------------------------------------------------------
DEFAULT_MODEL_CFG = {
    'channels_list': [32, 64, 96],
    'num_blocks': [2, 3, 4],
    'feat_channels': 32,
    'phys_hidden': 24,
    'use_noise_branch': True,
    'use_fft_branch': True,
    'use_cdaf': True,
    'ffn_expansion': 2.66,
}

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def resolve_device(device_str: str) -> str:
    if device_str == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'
    return device_str


def load_image(path: str) -> torch.Tensor:
    """Load image -> Tensor[3, H, W] float32 [0, 1]."""
    img = Image.open(path).convert('RGB')
    arr = np.array(img, dtype=np.float32) / 255.0  # HxWx3
    return torch.from_numpy(arr).permute(2, 0, 1)   # 3xHxW


def save_image(tensor: torch.Tensor, path: str):
    """Save Tensor[3, H, W] [0,1] as PNG."""
    arr = tensor.detach().float().cpu().clamp(0, 1).numpy()
    arr = (arr.transpose(1, 2, 0) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def print_device_info(device: str):
    print("-" * 50)
    print(f"  Device : {device}")
    if device.startswith('cuda'):
        idx = torch.cuda.current_device()
        print(f"  GPU    : {torch.cuda.get_device_name(idx)}")
        total_mb = torch.cuda.get_device_properties(idx).total_memory / 1024**2
        print(f"  VRAM   : {total_mb:.0f} MB")
    print(f"  PyTorch: {torch.__version__}")
    print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description='PhysDual-Retinex inference / TA verification')
    parser.add_argument('--input',      required=True,  help='Input directory (or single image file)')
    parser.add_argument('--output',     default='outputs', help='Output directory')
    parser.add_argument('--weights',    default=None,   help='Path to .pth checkpoint')
    parser.add_argument('--config',     default=None,   help='Optional YAML config (for model arch)')
    parser.add_argument('--device',     default='auto', help='auto | cuda | cpu | mps')
    parser.add_argument('--save-phys',  action='store_true',
                        help='Save physics intermediate visualizations (L_bar, M_N, I_lu)')
    parser.add_argument('--save-compare', dest='save_compare', action='store_true', default=True,
                        help='Save side-by-side comparison image (enabled by default)')
    parser.add_argument('--no-compare', dest='save_compare', action='store_false',
                        help='Disable saving side-by-side comparison images')
    args = parser.parse_args()

    set_seed(42)
    device = resolve_device(args.device)
    print_device_info(device)

    # -- Load config & weights (checkpoint config takes priority) -----------
    model_cfg = DEFAULT_MODEL_CFG.copy()

    # 1. YAML file (lowest priority)
    if args.config and os.path.isfile(args.config):
        import yaml
        with open(args.config, encoding='utf-8') as f:
            yaml_cfg = yaml.safe_load(f)
        model_cfg.update(yaml_cfg.get('model', {}))
        print(f"Config: {args.config}")

    # 2. Config embedded in checkpoint (highest priority)
    ckpt_state = None
    if args.weights and os.path.isfile(args.weights):
        ckpt_state = torch.load(args.weights, map_location='cpu')
        if 'config' in ckpt_state and 'model' in ckpt_state['config']:
            model_cfg.update(ckpt_state['config']['model'])

    full_cfg = {'model': model_cfg}

    # -- Build model -------------------------------------------------------
    model = build_model(full_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: PhysDualRetinex  |  Params: {n_params:.3f}M")

    # -- Load weights ------------------------------------------------------
    if ckpt_state is not None:
        state = ckpt_state
        # Support multiple checkpoint formats
        for key in ('model', 'state_dict', 'params'):
            if key in state:
                state = state[key]
                break
        # Strip DDP wrapper prefix
        state = {k.replace('module.', ''): v for k, v in state.items()}
        # Apply EMA shadow if present (best.pth stores it)
        ema_shadow = ckpt_state.get('ema_shadow') if isinstance(ckpt_state, dict) else None
        if ema_shadow:
            applied_ema = 0
            for name, val in ema_shadow.items():
                key = name.replace('module.', '')
                if key in state:
                    state[key] = val
                    applied_ema += 1
            print(f"  Applied EMA shadow weights ({applied_ema} tensors)")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Weights: {args.weights}")
        print(f"  missing={len(missing)}, unexpected={len(unexpected)}")
        if missing or unexpected:
            print("  (strict=False: size mismatches ignored, partial load)")
    elif args.weights:
        w = args.weights
        print(f"[WARN]  Weights not found: {w} -- running with random init (demo mode)")
    else:
        print("[WARN]  No --weights given -- running with random init (demo mode)")

    model.eval()

    # -- Gather input images -----------------------------------------------
    if os.path.isfile(args.input):
        img_paths = [args.input]
    elif os.path.isdir(args.input):
        img_paths = sorted([
            os.path.join(args.input, f) for f in os.listdir(args.input)
            if os.path.splitext(f)[1].lower() in IMG_EXTS
        ])
    else:
        print(f"[ERR] --input path not found: {args.input}")
        sys.exit(1)

    if not img_paths:
        print(f"[ERR] No images found in: {args.input}")
        sys.exit(1)

    print(f"Found {len(img_paths)} image(s) in {args.input}")
    os.makedirs(args.output, exist_ok=True)

    # -- Warm-up pass ------------------------------------------------------
    with torch.no_grad():
        dummy = torch.rand(1, 3, 64, 64).to(device)
        _ = model(dummy)
    if device.startswith('cuda'):
        torch.cuda.synchronize()

    # -- Inference loop ----------------------------------------------------
    latencies = []
    results_meta = []

    with torch.no_grad():
        for path in img_paths:
            fname  = os.path.basename(path)
            stem   = os.path.splitext(fname)[0]

            try:
                img_t = load_image(path)       # 3xHxW
            except Exception as e:
                print(f"  [ERR] Could not load {fname}: {e}")
                continue

            x = img_t.unsqueeze(0).to(device)  # 1x3xHxW

            # Time the forward pass
            if device.startswith('cuda'):
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            pred = model(x, return_intermediates=True)

            if device.startswith('cuda'):
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000
            latencies.append(lat_ms)

            out = pred['out'][0].cpu()  # 3xHxW

            # Save enhanced image
            out_path = os.path.join(args.output, f"{stem}_enhanced.png")
            save_image(out, out_path)

            # Save side-by-side comparison (enabled by default; disable via --no-compare)
            if args.save_compare:
                cmp_path = os.path.join(args.output, f"{stem}_compare.png")
                save_comparison(img_t, out, None, cmp_path)

            # Save physics intermediates (optional)
            phys_path = None
            if args.save_phys:
                phys_pred = {
                    'input': img_t,
                    'I_lu':  pred['I_lu'][0].cpu() if pred.get('I_lu') is not None else None,
                    'L_bar': pred['L_bar'][0].cpu() if pred.get('L_bar') is not None else None,
                    'M_N':   pred['M_N'][0].cpu()   if pred.get('M_N')  is not None else None,
                    'out':   out,
                }
                phys_dir  = os.path.join(args.output, 'phys_vis')
                phys_path = save_phys_intermediates(phys_pred, phys_dir, prefix=stem)

            results_meta.append({
                'file':        fname,
                'output':      out_path,
                'latency_ms':  f"{lat_ms:.1f}",
                'phys_vis':    phys_path or '',
            })
            print(f"  [{lat_ms:6.1f} ms]  {fname} -> {os.path.basename(out_path)}")

    # -- Summary -----------------------------------------------------------
    if latencies:
        avg_lat = sum(latencies) / len(latencies)
        print(f"\n{'-'*50}")
        print(f"  Processed : {len(latencies)} image(s)")
        print(f"  Avg latency: {avg_lat:.1f} ms/image  ({1000/avg_lat:.1f} FPS)  on {device}")
        if args.save_phys:
            print(f"  Physics vis: {os.path.join(args.output, 'phys_vis')}/")
        print(f"  Outputs    : {args.output}/")
        print(f"{'-'*50}")

        # Save run metadata
        meta_path = os.path.join(args.output, 'infer_meta.json')
        with open(meta_path, 'w') as f:
            json.dump({
                'device':       device,
                'n_params_M':   round(n_params, 3),
                'avg_lat_ms':   round(avg_lat, 2),
                'fps':          round(1000 / avg_lat, 1),
                'images':       results_meta,
            }, f, indent=2)
        print(f"  Metadata   : {meta_path}")


if __name__ == '__main__':
    main()
