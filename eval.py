#!/usr/bin/env python3
"""
PhysDual-Retinex -- Evaluation Entry Point
Outputs: per_image.csv & summary.csv, optionally saves enhanced images.

Usage:
  python eval.py --config configs/base_lol_v1.yaml --weights checkpoints/A3_lol_v1/best.pth
  python eval.py --config ... --smoke-test        # tiny random-data test
  python eval.py --config ... --gt-mean           # Retinexformer protocol (kept separate)
"""
import os, sys, argparse, csv, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml
from torch.utils.data import DataLoader

from models import build_model
from datasets import PairedDataset
from utils.metrics import compute_metrics, compute_psnr, compute_ssim, compute_lpips
from utils.seed import set_seed, export_environment
from utils.visualize import tensor_to_numpy, save_comparison


class SmokeEvalDataset(torch.utils.data.Dataset):
    def __init__(self, n=4, size=64):
        self.n, self.size = n, size

    def __len__(self): return self.n

    def __getitem__(self, idx):
        torch.manual_seed(100 + idx)
        low  = torch.rand(3, self.size, self.size)
        high = torch.clamp(low * 0.5 + 0.4, 0, 1)
        return low, high


def main():
    parser = argparse.ArgumentParser(description='PhysDual-Retinex Evaluation')
    parser.add_argument('--config',     required=True)
    parser.add_argument('--weights',    default=None, help='Path to .pth checkpoint')
    parser.add_argument('--gt-mean',    action='store_true', help='GT-mean-adjusted PSNR/SSIM protocol')
    parser.add_argument('--save-images', action='store_true')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(42)

    # -- Device -----------------------------------------------------------
    if torch.cuda.is_available():
        device = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f"Device: {device}")

    # -- Model ------------------------------------------------------------
    model = build_model(cfg).to(device)

    # -- Weights ----------------------------------------------------------
    if args.weights and os.path.isfile(args.weights):
        state = torch.load(args.weights, map_location='cpu')
        raw = state.get('model', state.get('state_dict', state))
        raw = {k.replace('module.', ''): v for k, v in raw.items()}
        # Handle EMA shadow from best.pth
        if 'ema_shadow' in state and state.get('ema_shadow'):
            for name, val in state['ema_shadow'].items():
                key = f"{name}"
                if key in raw:
                    raw[key] = val
        missing, unexpected = model.load_state_dict(raw, strict=False)
        print(f"Loaded weights: {args.weights}  (missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        w = args.weights or "(none)"
        print(f"[WARN] Weights not found or not given: {w} -- using random init")

    # -- Dataset -----------------------------------------------------------
    if args.smoke_test:
        test_ds = SmokeEvalDataset(n=4, size=64)
    else:
        test_ds = PairedDataset(cfg, split='test')
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"Test set: {len(test_ds)} images")

    out_dir = args.output_dir or cfg.get('eval', {}).get('output_dir', 'results/eval')
    os.makedirs(out_dir, exist_ok=True)
    if args.save_images:
        os.makedirs(os.path.join(out_dir, 'images'), exist_ok=True)

    # -- LPIPS (optional, skipped in smoke-test to avoid 233MB download) ----
    lpips_fn = None
    if not args.smoke_test:
        try:
            import lpips as lpips_lib
            lpips_fn = lpips_lib.LPIPS(net='alex').to(device)
            print("LPIPS: enabled (alexnet)")
        except Exception as e:
            print(f"LPIPS: unavailable ({e})")
    else:
        print("LPIPS: skipped (smoke-test mode)")

    # -- Evaluate ----------------------------------------------------------
    model.eval()
    per_image_rows = []
    sum_psnr = sum_ssim = sum_lpips = n = 0
    sum_psnr_gt = sum_ssim_gt = 0
    latencies = []

    proto = 'gt_mean' if args.gt_mean else 'standard'
    print(f"Protocol: {proto}  (PSNR/SSIM, data_range=1.0)")

    with torch.no_grad():
        for idx, (low, high) in enumerate(loader):
            low, high = low.to(device), high.to(device)

            t0 = time.perf_counter()
            pred = model(low)
            out = pred['out'] if isinstance(pred, dict) else pred
            latencies.append((time.perf_counter() - t0) * 1000)

            for i in range(out.shape[0]):
                psnr = compute_psnr(out[i], high[i])
                ssim = compute_ssim(out[i], high[i])
                lp   = compute_lpips(out[i], high[i], lpips_fn=lpips_fn) if lpips_fn else None
                # Also compute GT-mean protocol separately for reference
                psnr_g = compute_psnr(out[i], high[i], gt_mean=True)
                ssim_g = compute_ssim(out[i], high[i], gt_mean=True)

                sum_psnr += psnr; sum_ssim += ssim
                sum_psnr_gt += psnr_g; sum_ssim_gt += ssim_g
                if lp is not None: sum_lpips += lp
                n += 1

                row = {
                    'image': f"{idx:04d}",
                    'psnr': f"{psnr:.4f}",
                    'ssim': f"{ssim:.4f}",
                    'lpips': f"{lp:.4f}" if lp is not None else 'N/A',
                    'psnr_gtmean': f"{psnr_g:.4f}",
                    'ssim_gtmean': f"{ssim_g:.4f}",
                }
                per_image_rows.append(row)

                if args.save_images and idx < 50:
                    save_comparison(low[i].cpu(), out[i].cpu(), high[i].cpu(),
                                    os.path.join(out_dir, 'images', f"{idx:04d}_compare.png"))

    # -- Summary -----------------------------------------------------------
    avg_psnr  = sum_psnr / max(n, 1)
    avg_ssim  = sum_ssim / max(n, 1)
    avg_lpips = (sum_lpips / n) if lpips_fn and n else None
    avg_psnr_g = sum_psnr_gt / max(n, 1)
    avg_ssim_g = sum_ssim_gt / max(n, 1)
    avg_lat   = sum(latencies) / max(len(latencies), 1)

    # per-image CSV
    per_csv = os.path.join(out_dir, 'per_image.csv')
    with open(per_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image', 'psnr', 'ssim', 'lpips',
                                          'psnr_gtmean', 'ssim_gtmean'])
        w.writeheader()
        w.writerows(per_image_rows)

    # summary CSV
    summary_row = {
        'protocol':   proto,
        'n_images':   n,
        'psnr':       f"{avg_psnr:.4f}",
        'ssim':       f"{avg_ssim:.4f}",
        'lpips':      f"{avg_lpips:.4f}" if avg_lpips is not None else 'N/A',
        'psnr_gtmean': f"{avg_psnr_g:.4f}",
        'ssim_gtmean': f"{avg_ssim_g:.4f}",
        'latency_ms': f"{avg_lat:.2f}",
    }
    sum_csv = os.path.join(out_dir, 'summary.csv')
    with open(sum_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
        w.writeheader()
        w.writerow(summary_row)

    print(f"\n{'='*50}")
    print(f"  PSNR  = {avg_psnr:.2f} dB  (GT-mean: {avg_psnr_g:.2f} dB)")
    print(f"  SSIM  = {avg_ssim:.4f}    (GT-mean: {avg_ssim_g:.4f})")
    if avg_lpips is not None:
        print(f"  LPIPS = {avg_lpips:.4f}")
    print(f"  Latency = {avg_lat:.1f} ms/image  on {device}")
    print(f"{'='*50}")
    print(f"  per_image.csv -> {per_csv}")
    print(f"  summary.csv   -> {sum_csv}")
    if args.save_images:
        print(f"  images -> {os.path.join(out_dir, 'images')}")


if __name__ == '__main__':
    main()
