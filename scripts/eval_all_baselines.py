#!/usr/bin/env python3
"""Unified evaluation of all models (Zero-DCE, SCI, Retinexformer, Ours) on the same test protocol."""

import os, sys, argparse, csv, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from datasets import PairedDataset
from utils.metrics import compute_metrics


def evaluate_model(model, test_loader, device, gt_mean=False):
    model.eval()
    all_metrics = []
    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, (list, tuple)):
                low, high = batch[0].to(device), batch[1].to(device)
            else:
                low = batch.to(device); high = None

            t0 = time.perf_counter()
            out = model(low)
            if isinstance(out, dict): out = out['out']
            latency = (time.perf_counter() - t0) * 1000

            if high is not None:
                for i in range(low.shape[0]):
                    m = compute_metrics(out[i], high[i], gt_mean=gt_mean)
                    m['latency_ms'] = latency / low.shape[0]
                    all_metrics.append(m)

    if not all_metrics: return {}
    avg = {}
    for key in all_metrics[0]:
        vals = [m[key] for m in all_metrics if m[key] is not None]
        avg[key] = sum(vals) / len(vals) if vals else None
    return avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',      default='configs/ablation_A4_semi.yaml')
    parser.add_argument('--weights-dir', default='checkpoints/', help='Root dir to find model weights')
    parser.add_argument('--output',      default='results/baselines_unified.csv')
    parser.add_argument('--device',      default='auto')
    parser.add_argument('--gt-mean',     action='store_true')
    parser.add_argument('--save-images', action='store_true')
    args = parser.parse_args()

    import yaml
    with open(args.config) as f: cfg = yaml.safe_load(f)

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    print(f"Device: {device}")

    # Build test loader
    test_ds = PairedDataset(cfg, split='test')
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"Test set: {len(test_ds)} images")

    from models import PhysDualRetinex
    from models.baselines import ZeroDCE, SCI, RetinexformerWrapper

    # Models to evaluate
    model_specs = [
        ('Zero-DCE',             ZeroDCE(),                     os.path.join(args.weights_dir, 'zerodce.pth')),
        ('SCI',                  SCI(),                         os.path.join(args.weights_dir, 'sci.pth')),
        ('Retinexformer',        RetinexformerWrapper(),        os.path.join(args.weights_dir, 'retinexformer.pth')),
        ('PhysDual-Retinex (A4)', PhysDualRetinex(cfg['model']), os.path.join(args.weights_dir, 'best.pth')),
    ]

    rows = []
    for name, model, wpath in model_specs:
        print(f"\nEvaluating: {name}")
        if os.path.isfile(wpath):
            ckpt = torch.load(wpath, map_location='cpu')
            state = ckpt.get('state_dict', ckpt.get('model', ckpt)) if isinstance(ckpt, dict) else ckpt
            state = {k.replace('module.', ''): v for k, v in state.items()}
            if isinstance(ckpt, dict) and ckpt.get('ema_shadow'):
                for k, v in ckpt['ema_shadow'].items():
                    k_clean = k.replace('module.', '')
                    if k_clean in state:
                        state[k_clean] = v
            try: model.load_state_dict(state, strict=False)
            except Exception as e:   print(f"  Warning loading weights: {e}")
        else:
            print(f"  Warning: Weights not found: {wpath}  (using random init for structure check)")

        model = model.to(device)
        metrics = evaluate_model(model, test_loader, device, gt_mean=args.gt_mean)
        if metrics:
            row = {'model': name}
            row.update({k: f'{v:.4f}' if v is not None else 'N/A' for k, v in metrics.items()})
            rows.append(row)
            psnr = metrics.get('psnr', 'N/A')
            ssim = metrics.get('ssim', 'N/A')
            if isinstance(psnr, float):
                print(f"  PSNR: {psnr:.2f} dB   SSIM: {ssim:.4f}")
            else:
                print("  No results")

    if rows:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader(); writer.writerows(rows)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
