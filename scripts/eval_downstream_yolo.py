#!/usr/bin/env python3
"""
Downstream evaluation: apply image enhancement then run YOLOv8 detection.
Compares: Original low-light vs Enhanced -> detection quality improvement.
Requires ultralytics (pip install ultralytics).
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from PIL import Image


def enhance_image(model, img_tensor, device):
    model.eval()
    with torch.no_grad():
        out = model(img_tensor.unsqueeze(0).to(device))
        if isinstance(out, dict): out = out['out']
    return out.squeeze(0).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir',  required=True, help='Directory of low-light images')
    parser.add_argument('--weights',    default='checkpoints/A3_lol_v1/best.pth')
    parser.add_argument('--config',     default='configs/base_lol_v1.yaml')
    parser.add_argument('--output-dir', default='results/yolo_detection')
    parser.add_argument('--device',     default='auto')
    parser.add_argument('--conf',       type=float, default=0.25)
    args = parser.parse_args()

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device

    import yaml
    with open(args.config) as f: cfg = yaml.safe_load(f)

    from models import PhysDualRetinex
    model = PhysDualRetinex(cfg['model']).to(device)
    if os.path.isfile(args.weights):
        state = torch.load(args.weights, map_location='cpu')
        if 'model' in state:      state = state['model']
        elif 'state_dict' in state: state = state['state_dict']
        model.load_state_dict(state, strict=False)
        print(f"Loaded weights: {args.weights}")

    try:
        from ultralytics import YOLO
        yolo = YOLO('yolov8n.pt')
    except ImportError:
        print("ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    import torchvision.transforms.functional as TF
    IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp'}
    img_files = [f for f in sorted(os.listdir(args.input_dir))
                 if os.path.splitext(f)[1].lower() in IMG_EXTS]

    os.makedirs(args.output_dir, exist_ok=True)

    results_summary = []
    for fname in img_files[:20]:  # limit to 20 for quick eval
        path = os.path.join(args.input_dir, fname)
        img_pil = Image.open(path).convert('RGB')
        img_t = TF.to_tensor(img_pil)

        # Enhance
        enhanced = enhance_image(model, img_t, device)
        enhanced_arr = (enhanced.numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
        enhanced_pil = Image.fromarray(enhanced_arr)

        # Save enhanced
        enh_path = os.path.join(args.output_dir, f'enhanced_{fname}')
        enhanced_pil.save(enh_path)

        # Detect on original and enhanced
        res_orig = yolo(path,     conf=args.conf, verbose=False)
        res_enh  = yolo(enh_path, conf=args.conf, verbose=False)

        n_orig = len(res_orig[0].boxes) if res_orig[0].boxes is not None else 0
        n_enh  = len(res_enh[0].boxes)  if res_enh[0].boxes  is not None else 0
        results_summary.append({'file': fname, 'detections_low': n_orig, 'detections_enhanced': n_enh})
        print(f"  {fname}: orig={n_orig} dets -> enhanced={n_enh} dets")

    import csv
    csv_path = os.path.join(args.output_dir, 'yolo_comparison.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'detections_low', 'detections_enhanced'])
        w.writeheader(); w.writerows(results_summary)
    print(f"\nSaved to {csv_path}")


if __name__ == '__main__':
    main()
