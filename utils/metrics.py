import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


def compute_psnr(
    pred:       torch.Tensor,
    target:     torch.Tensor,
    data_range: float = 1.0,
    gt_mean:    bool  = False,
) -> float:
    """
    Compute PSNR in dB.

    Args:
        pred, target : Bx3xHxW or 3xHxW float tensors in [0, data_range].
        data_range   : maximum signal value (default 1.0).
        gt_mean      : if True, shift pred mean to match target mean before computing
                       (Retinexformer evaluation protocol).

    Returns:
        PSNR in dB as a Python float (inf when MSE == 0).
    """
    pred   = pred.float()
    target = target.float()

    if gt_mean:
        pred = pred + (target.mean() - pred.mean())
        pred = pred.clamp(0.0, data_range)

    mse = (pred - target).pow(2).mean()
    if mse == 0:
        return float('inf')
    return (10.0 * torch.log10(torch.tensor(data_range ** 2) / mse)).item()


def compute_ssim(
    pred:       torch.Tensor,
    target:     torch.Tensor,
    data_range: float = 1.0,
    gt_mean:    bool  = False,
) -> float:
    """
    Compute SSIM.  Uses skimage when available, otherwise falls back to a manual
    avg_pool2d-based implementation.

    Args:
        pred, target : Bx3xHxW or 3xHxW float tensors in [0, data_range].
        data_range   : maximum signal value.
        gt_mean      : shift pred mean to match target mean before computing.

    Returns:
        Mean SSIM as a Python float.
    """
    pred   = pred.float()
    target = target.float()

    if gt_mean:
        pred = pred + (target.mean() - pred.mean())
        pred = pred.clamp(0.0, data_range)

    try:
        from skimage.metrics import structural_similarity as sk_ssim
        pred_np = pred.cpu().numpy()
        tgt_np  = target.cpu().numpy()

        if pred_np.ndim == 4:
            vals = [
                sk_ssim(
                    p.transpose(1, 2, 0),
                    t.transpose(1, 2, 0),
                    data_range=data_range,
                    channel_axis=2,
                )
                for p, t in zip(pred_np, tgt_np)
            ]
            return float(np.mean(vals))
        else:
            return float(
                sk_ssim(
                    pred_np.transpose(1, 2, 0),
                    tgt_np.transpose(1, 2, 0),
                    data_range=data_range,
                    channel_axis=2,
                )
            )

    except ImportError:
        # Manual SSIM via avg_pool2d
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2
        kernel_size = 11
        pad = kernel_size // 2

        if pred.ndim == 3:
            pred   = pred.unsqueeze(0)
            target = target.unsqueeze(0)

        mu1    = F.avg_pool2d(pred,   kernel_size, stride=1, padding=pad)
        mu2    = F.avg_pool2d(target, kernel_size, stride=1, padding=pad)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu12   = mu1 * mu2

        s1  = F.avg_pool2d(pred   * pred,   kernel_size, stride=1, padding=pad) - mu1_sq
        s2  = F.avg_pool2d(target * target, kernel_size, stride=1, padding=pad) - mu2_sq
        s12 = F.avg_pool2d(pred   * target, kernel_size, stride=1, padding=pad) - mu12

        ssim_map = ((2.0 * mu12 + C1) * (2.0 * s12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (s1 + s2 + C2) + 1e-8
        )
        return ssim_map.mean().item()


def compute_lpips(
    pred:     torch.Tensor,
    target:   torch.Tensor,
    lpips_fn=None,
) -> Optional[float]:
    """
    Compute LPIPS perceptual distance.

    Args:
        pred, target : Bx3xHxW or 3xHxW float tensors in [0,1].
        lpips_fn     : optional pre-instantiated lpips.LPIPS model.

    Returns:
        Mean LPIPS as a Python float, or None if the lpips package is not installed.
    """
    if lpips_fn is None:
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net='alex').to(pred.device)
        except ImportError:
            return None

    with torch.no_grad():
        p = pred.float()   * 2.0 - 1.0   # [0,1] -> [-1,1]
        t = target.float() * 2.0 - 1.0
        if p.ndim == 3:
            p = p.unsqueeze(0)
            t = t.unsqueeze(0)
        return lpips_fn(p, t).mean().item()


def compute_metrics(
    pred:     torch.Tensor,
    target:   torch.Tensor,
    gt_mean:  bool  = False,
    lpips_fn=None,
) -> dict:
    """
    Compute PSNR, SSIM, and LPIPS for a single image pair.

    Returns:
        dict with keys 'psnr', 'ssim', 'lpips'.
    """
    return {
        'psnr':  compute_psnr(pred,  target, gt_mean=gt_mean),
        'ssim':  compute_ssim(pred,  target, gt_mean=gt_mean),
        'lpips': compute_lpips(pred, target, lpips_fn=lpips_fn),
    }


def compute_flops(
    model,
    input_size: tuple = (1, 3, 256, 256),
    device:     str   = 'cpu',
) -> dict:
    """
    Estimate FLOPs and parameter count using thop when available.

    Returns:
        dict with keys 'flops', 'params', 'flops_str', 'params_str'.
    """
    try:
        from thop import profile, clever_format
        x = torch.randn(*input_size).to(device)
        flops, params = profile(model.to(device), inputs=(x,), verbose=False)
        flops_str, params_str = clever_format([flops, params], '%.3f')
        return {
            'flops':      flops,
            'params':     params,
            'flops_str':  flops_str,
            'params_str': params_str,
        }
    except ImportError:
        params = sum(p.numel() for p in model.parameters())
        return {
            'flops':      None,
            'params':     params,
            'flops_str':  'N/A (thop not installed)',
            'params_str': f'{params / 1e6:.3f}M',
        }


def measure_latency(
    model,
    input_size: tuple = (1, 3, 256, 256),
    device:     str   = 'cuda',
    n_warmup:   int   = 20,
    n_runs:     int   = 100,
) -> dict:
    """
    Measure average inference latency over *n_runs* forward passes.

    Returns:
        dict with keys 'latency_ms' and 'fps'.
    """
    import time
    model = model.eval().to(device)
    x     = torch.randn(*input_size).to(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)
        if device == 'cuda':
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / n_runs * 1000.0  # ms

    return {'latency_ms': elapsed, 'fps': 1000.0 / elapsed}
