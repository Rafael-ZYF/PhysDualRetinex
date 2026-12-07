import os
from typing import Optional, List

import torch
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')   # non-interactive backend -- must be set before importing pyplot
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """
    Convert a Bx3xHxW or 3xHxW tensor to an HxWx3 uint8 numpy array.

    Values are clamped to [0, 1] and scaled to [0, 255].
    """
    if t.ndim == 4:
        t = t[0]
    arr = t.detach().float().cpu().clamp(0.0, 1.0).numpy().transpose(1, 2, 0)
    return (arr * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# save_comparison
# ---------------------------------------------------------------------------

def save_comparison(
    low:         torch.Tensor,
    enhanced:    torch.Tensor,
    gt:          Optional[torch.Tensor],
    save_path:   str,
    zoom_region: Optional[tuple] = None,
):
    """
    Save a side-by-side comparison: Low | Enhanced | GT (when available).

    Args:
        low          : low-light input tensor
        enhanced     : model output tensor
        gt           : ground-truth tensor (may be None for unpaired eval)
        save_path    : destination file path (.png or .jpg)
        zoom_region  : optional (x1, y1, x2, y2) pixel box -- draws a red rectangle
                       on each panel highlighting the region
    """
    imgs   = [tensor_to_numpy(low), tensor_to_numpy(enhanced)]
    labels = ['Low-Light Input', 'PhysDual-Retinex (Ours)']
    if gt is not None:
        imgs.append(tensor_to_numpy(gt))
        labels.append('Ground Truth')

    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, img, label in zip(axes, imgs, labels):
        ax.imshow(img)
        ax.set_title(label, fontsize=11)
        ax.axis('off')
        if zoom_region is not None:
            x1, y1, x2, y2 = zoom_region
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor='red', facecolor='none',
            )
            ax.add_patch(rect)

    plt.tight_layout(pad=0.5)
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# save_phys_intermediates
# ---------------------------------------------------------------------------

def save_phys_intermediates(pred_dict: dict, save_dir: str, prefix: str = 'img') -> Optional[str]:
    """
    Save a figure showing physics intermediate tensors from pred_dict.

    Expected keys (all optional):
        'input'  : low-light input (I)
        'I_lu'   : pre-illuminated image
        'L_bar'  : illumination map (shown as heatmap when single-channel)
        'M_N'    : noise confidence map (single-channel heatmap)
        'out'    : enhanced output (J_hat)

    Args:
        pred_dict : model output dict (may contain any subset of the above keys)
        save_dir  : directory where the figure is written
        prefix    : filename prefix

    Returns:
        Absolute path of the saved figure, or None if no data was available.
    """
    os.makedirs(save_dir, exist_ok=True)

    keys_titles = [
        ('input', 'Low-Light Input (I)'),
        ('I_lu',  'Pre-Illuminated (I_lu)'),
        ('L_bar', 'Illumination Map (L_bar)'),
        ('M_N',   'Noise Confidence (M_N)'),
        ('out',   'Enhanced Output (J_hat)'),
    ]

    available = {k: v for k, v in pred_dict.items() if v is not None and k in dict(keys_titles)}
    n = sum(1 for k, _ in keys_titles if k in available)
    if n == 0:
        return None

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    ax_idx = 0
    for key, title in keys_titles:
        if key not in available:
            continue
        t = available[key]
        if t.ndim == 4:
            t = t[0]
        t_raw = t.detach().float().cpu()

        ax = axes[ax_idx]
        ax_idx += 1
        ax.axis('off')

        if key == 'L_bar':
            # Illumination multiplier L_bar (>0.1) often exceeds 1.0; render mean gain as heatmap
            l_map = t_raw.mean(dim=0) if t_raw.shape[0] > 1 else t_raw[0]
            vmin = float(l_map.min().item())
            vmax = float(l_map.max().item())
            ax.set_title(f"{title}\n[{vmin:.2f}, {vmax:.2f}]", fontsize=9)
            ax.imshow(l_map.numpy(), cmap='inferno', vmin=vmin, vmax=max(vmax, vmin + 1e-6))
        else:
            t_np = t_raw.clamp(0.0, 1.0)
            ax.set_title(title, fontsize=9)
            if t_np.shape[0] == 1:
                ax.imshow(t_np[0].numpy(), cmap='hot', vmin=0.0, vmax=1.0)
            else:
                ax.imshow(t_np.numpy().transpose(1, 2, 0))

    plt.tight_layout(pad=0.3)
    out_path = os.path.join(save_dir, f'{prefix}_phys.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# generate_arch_figure
# ---------------------------------------------------------------------------

def generate_arch_figure(save_path: str = 'fig1_arch.pdf'):
    """
    Generate a labeled architecture schematic for PhysDual-Retinex.

    Args:
        save_path : destination file path (.pdf or .png)
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis('off')

    boxes = [
        (0.3,  1.5, 1.4, 1.0, 'Low-Light\nInput $I$',                        '#AED6F1'),
        (2.0,  1.5, 1.8, 1.0, 'PhysEstimator\n$\\bar{L}, F_L, M_N, F_N$',    '#A9DFBF'),
        (4.2,  1.5, 1.4, 1.0, 'Pre-Illum.\n$I_{lu} = I \\odot \\bar{L}$',    '#FAD7A0'),
        (6.0,  0.6, 1.8, 2.8, 'DualDomain\nU-Net\n(INDD Blocks)',             '#D7BDE2'),
        (8.2,  1.5, 1.4, 1.0, 'Residual\n$\\Delta R$',                        '#F9E79F'),
        (10.0, 1.5, 1.6, 1.0, 'Output\n$\\hat{J}$',                           '#ABEBC6'),
    ]

    for x, y, w, h, label, color in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle='round,pad=0.1',
            linewidth=1.5, edgecolor='#555555', facecolor=color,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label,
                ha='center', va='center', fontsize=8, wrap=True)

    arrow_kw = dict(arrowstyle='->', color='#333333', lw=1.5)

    # I -> PhysEstimator
    ax.annotate('', xy=(2.0, 2.0), xytext=(1.7, 2.0), arrowprops=arrow_kw)
    # PhysEstimator -> Pre-Illum
    ax.annotate('', xy=(4.2, 2.0), xytext=(3.8, 2.0), arrowprops=arrow_kw)
    # Pre-Illum -> DualDomain
    ax.annotate('', xy=(6.0, 2.0), xytext=(5.6, 2.0), arrowprops=arrow_kw)
    # F_L/M_N/F_N -> DualDomain (dashed)
    ax.annotate('', xy=(6.9, 0.6), xytext=(2.9, 1.5),
                arrowprops=dict(arrowstyle='->', color='#777777', lw=1.2,
                                linestyle='dashed'))
    # DualDomain -> ?R
    ax.annotate('', xy=(8.2, 2.0), xytext=(7.8, 2.0), arrowprops=arrow_kw)
    # ?R -> Output
    ax.annotate('', xy=(10.0, 2.0), xytext=(9.6, 2.0), arrowprops=arrow_kw)
    # I_lu skip connection (top, dotted)
    ax.annotate('', xy=(9.4, 2.9), xytext=(5.1, 2.9),
                arrowprops=dict(arrowstyle='->', color='#999999', lw=1.2,
                                linestyle='dotted',
                                connectionstyle='arc3,rad=0.0'))

    ax.text(6.0, 3.65, 'PhysDual-Retinex Architecture',
            ha='center', va='center', fontsize=12, fontweight='bold')

    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    fmt = 'pdf' if save_path.endswith('.pdf') else 'png'
    plt.savefig(save_path, dpi=200, bbox_inches='tight', format=fmt)
    plt.close(fig)
    print(f"Architecture figure saved to {save_path}")
