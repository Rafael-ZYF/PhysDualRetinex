#!/usr/bin/env python3
"""Plot training history and evaluate the best checkpoint with comparison images.

The old --log option reconstructs only points actually present in a console log.
New training runs save per-epoch history.csv in the checkpoint directory.
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml


EPOCH_RE = re.compile(r'^\[Ep\s+(\d+)/(\d+)\]\s+(.*)$')
VALIDATION_RE = re.compile(r'^\s+Val\s+PSNR=([\d.]+)\s+SSIM=([\d.]+)')
LOSS_RE = re.compile(r'([a-z_]+)=([\d.eE+-]+)')
COLOR = '#257de0'


def read_log(path, eval_every):
    """Recover the logged samples; validation is written every eval_every epochs."""
    rows = {}
    val_epoch = 0
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            match = EPOCH_RE.match(line)
            if match:
                epoch = int(match.group(1))
                # A later loss line anchors the next validation even when earlier
                # lines were omitted from a partial log.
                val_epoch = max(val_epoch, ((epoch - 1) // eval_every) * eval_every)
                rows.setdefault(epoch, {'epoch': epoch}).update(
                    {key: float(value) for key, value in LOSS_RE.findall(match.group(3))}
                )
            match = VALIDATION_RE.match(line)
            if match:
                val_epoch += eval_every
                rows.setdefault(val_epoch, {'epoch': val_epoch}).update(
                    val_psnr=float(match.group(1)), val_ssim=float(match.group(2))
                )
    return [rows[epoch] for epoch in sorted(rows)]


def read_history(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return [{key: (int(value) if key == 'epoch' else float(value))
                 for key, value in row.items() if value not in ('', None)}
                for row in csv.DictReader(stream)]


def plot_curves(rows, destination, sparse=False):
    if not rows:
        raise ValueError('No training metrics found to plot')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    plots = [('total', 'Training loss', 'Loss'),
             ('val_psnr', 'Validation PSNR', 'PSNR (dB)'),
             ('val_ssim', 'Validation SSIM', 'SSIM')]
    for ax, (key, title, unit) in zip(axes, plots):
        points = [(row['epoch'], row[key]) for row in rows if key in row]
        if points:
            x, y = zip(*points)
            ax.plot(x, y, color=COLOR, linewidth=2, marker='o' if len(points) < 50 else None,
                    markersize=3)
            if key == 'val_psnr':
                best = max(points, key=lambda point: point[1])
                ax.scatter([best[0]], [best[1]], s=48, color=COLOR, zorder=3)
                ax.text(.02, .97, f'Best {best[1]:.2f} dB | epoch {best[0]}',
                        transform=ax.transAxes, va='top', ha='left',
                        color='#252525', fontsize=9)
        else:
            ax.text(.5, .5, 'Not recorded', ha='center', va='center',
                    transform=ax.transAxes, color='#666666')
        ax.set(title=title, ylabel=unit)
        ax.grid(axis='y', color='#e5e7eb', linewidth=.7)
    axes[-1].set_xlabel('Epoch')
    if sparse:
        fig.suptitle('Training curves (historical log: sampled points only)', fontsize=12)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, facecolor='white')
    plt.close(fig)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--checkpoint-dir', type=Path,
                        help='Override experiment.output_dir (for smoke tests)')
    parser.add_argument('--output-dir', type=Path, help='Override eval.output_dir')
    parser.add_argument('--log', type=Path, help='Recover sparse curves from an old log')
    parser.add_argument('--smoke-test', action='store_true', help='Use synthetic evaluation data')
    parser.add_argument('--curves-only', action='store_true', help='Skip checkpoint evaluation')
    args = parser.parse_args()

    with args.config.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    checkpoint_dir = args.checkpoint_dir or Path(config['experiment']['output_dir'])
    result_dir = args.output_dir or Path(config.get('eval', {}).get('output_dir', 'results/eval'))
    if args.smoke_test:
        result_dir = result_dir / '_smoke'
    if args.log:
        rows = read_log(args.log, config['training'].get('eval_every', 10))
    else:
        history = checkpoint_dir / 'history.csv'
        rows = read_history(history) if history.is_file() else []
    if rows:
        curve_path = plot_curves(rows, result_dir / 'training_curves.png', sparse=bool(args.log))
        print(f'Training curves: {curve_path} ({len(rows)} recorded epochs)', flush=True)
    else:
        print('No training history found; skipping curves.', flush=True)

    if args.curves_only:
        return
    weights = checkpoint_dir / 'best.pth'
    if not weights.is_file():
        print(f'No best checkpoint at {weights}; skipping comparison images.', flush=True)
        return
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'eval.py'),
               '--config', str(args.config), '--weights', str(weights),
               '--output-dir', str(result_dir), '--save-images']
    if args.smoke_test:
        command.append('--smoke-test')
    subprocess.run(command, check=True)
    print(f'Comparison images: {result_dir / "images"}', flush=True)


if __name__ == '__main__':
    main()
