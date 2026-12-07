import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import lpips as lpips_lib
    _LPIPS_AVAILABLE = True
except ImportError:
    _LPIPS_AVAILABLE = False


class PhysDualLoss(nn.Module):
    """
    Physics-guided dual-domain loss for PhysDual-Retinex low-light enhancement.

    Components:
        - Charbonnier reconstruction loss (L_rec)
        - Frequency domain loss with amplitude + complex terms (L_freq)
        - Differentiable SSIM loss (L_ssim)
        - Noise confidence map self-supervised loss (L_noise)
        - Total variation smoothness on illumination map (L_tv)
        - Semi-supervised unlabeled loss (L_semi, optional)
        - LPIPS perceptual loss (optional)
    """

    def __init__(self, cfg: dict):
        super().__init__()

        self.lambda_rec     = cfg.get('lambda_rec',     1.0)
        self.lambda_freq    = cfg.get('lambda_freq',    0.1)
        self.lambda_ssim    = cfg.get('lambda_ssim',    0.2)
        self.lambda_noise   = cfg.get('lambda_noise',   0.05)
        self.lambda_tv      = cfg.get('lambda_tv',      0.01)
        self.use_semi_sup   = cfg.get('use_semi_sup',   False)
        self.lambda_semi    = cfg.get('lambda_semi',    0.03)
        self.use_lpips      = cfg.get('use_lpips',      False)
        self.lambda_lpips   = cfg.get('lambda_lpips',   0.1)
        self.lambda_amp     = cfg.get('lambda_amp',     0.1)
        self.lambda_complex = cfg.get('lambda_complex', 0.05)

        self.lpips_fn = None
        if self.use_lpips:
            if _LPIPS_AVAILABLE:
                self.lpips_fn = lpips_lib.LPIPS(net='alex')
            else:
                self.use_lpips = False

    def _ssim_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Differentiable SSIM loss using avg_pool2d as a fast Gaussian approximation.
        Returns scalar 1 - SSIM, where SSIM in [0,1].
        x, y: BxCxHxW float tensors in [0,1].
        """
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        kernel_size = 11
        pad = kernel_size // 2

        mu_x = F.avg_pool2d(x, kernel_size, stride=1, padding=pad)
        mu_y = F.avg_pool2d(y, kernel_size, stride=1, padding=pad)

        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sig_x2 = F.avg_pool2d(x * x, kernel_size, stride=1, padding=pad) - mu_x2
        sig_y2 = F.avg_pool2d(y * y, kernel_size, stride=1, padding=pad) - mu_y2
        sig_xy = F.avg_pool2d(x * y, kernel_size, stride=1, padding=pad) - mu_xy

        numerator   = (2.0 * mu_xy + C1) * (2.0 * sig_xy + C2)
        denominator = (mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2)
        ssim_map = numerator / (denominator + 1e-8)
        return 1.0 - ssim_map.mean()

    def forward(
        self,
        pred: dict,
        target: torch.Tensor,
        x_unlab=None,
        pred_unlab=None,
    ) -> dict:
        """
        Compute total PhysDual loss.

        Args:
            pred:        model output dict with keys 'out', 'L_bar', 'I_lu', 'M_N'
            target:      GT image Bx3xHxW float [0,1]
            x_unlab:     unlabeled input (optional) Bx3xHxW
            pred_unlab:  model output for unlabeled input (optional)

        Returns:
            dict of named loss scalars including 'total'
        """
        device = target.device
        device_type = device.type if hasattr(device, 'type') else 'cuda'

        # ------------------------------------------------------------------
        # 1. Charbonnier reconstruction loss
        # ------------------------------------------------------------------
        L_rec = torch.sqrt((pred['out'] - target) ** 2 + 1e-6).mean()

        # ------------------------------------------------------------------
        # 2. Frequency domain loss (must run in float32, AMP disabled)
        # ------------------------------------------------------------------
        with torch.amp.autocast(device_type=device_type, enabled=False):
            F_pred = torch.fft.rfft2(pred['out'].float())
            F_tgt  = torch.fft.rfft2(target.float())
            A_pred = torch.sqrt(F_pred.real ** 2 + F_pred.imag ** 2 + 1e-8)
            A_tgt  = torch.sqrt(F_tgt.real  ** 2 + F_tgt.imag  ** 2 + 1e-8)
            L_amp  = (A_pred - A_tgt).abs().mean()
            L_cplx = ((F_pred.real - F_tgt.real).abs().mean() +
                      (F_pred.imag - F_tgt.imag).abs().mean())
        L_freq = self.lambda_amp * L_amp + self.lambda_complex * L_cplx

        # ------------------------------------------------------------------
        # 3. SSIM loss
        # ------------------------------------------------------------------
        L_ssim = self._ssim_loss(pred['out'], target)

        # ------------------------------------------------------------------
        # 4. Noise confidence map self-supervised loss
        # ------------------------------------------------------------------
        M_N = pred.get('M_N', None)
        if M_N is not None:
            err     = pred['I_lu'] - target                                  # Bx3xHxW
            err_low = F.avg_pool2d(err.abs(), 5, stride=1, padding=2)
            E_hf    = (err.abs() - err_low).abs().mean(dim=1, keepdim=True)  # Bx1xHxW

            B_sz       = E_hf.shape[0]
            E_hf_norm  = E_hf.detach()
            flat       = E_hf_norm.view(B_sz, -1)
            mn         = flat.min(dim=1)[0].view(B_sz, 1, 1, 1)
            mx         = flat.max(dim=1)[0].view(B_sz, 1, 1, 1)
            E_hf_norm  = (E_hf_norm - mn) / (mx - mn + 1e-8)

            L_noise = (M_N - E_hf_norm).abs().mean()
        else:
            L_noise = torch.zeros(1, device=device)

        # ------------------------------------------------------------------
        # 5. Total variation loss on illumination map L_bar
        # ------------------------------------------------------------------
        Lbar = pred['L_bar']
        L_tv = ((Lbar[:, :, 1:, :] - Lbar[:, :, :-1, :]).abs().mean() +
                (Lbar[:, :, :, 1:] - Lbar[:, :, :, :-1]).abs().mean())

        # ------------------------------------------------------------------
        # 6. Semi-supervised unlabeled loss (optional)
        # ------------------------------------------------------------------
        L_semi = torch.zeros(1, device=device)
        if self.use_semi_sup and x_unlab is not None and pred_unlab is not None:
            J_u = pred_unlab['out']

            # Spatial consistency: adjacent pixel squared differences
            L_spa = (
                (J_u[:, :, 1:, :] - J_u[:, :, :-1, :]).pow(2).mean() +
                (J_u[:, :, :, 1:] - J_u[:, :, :, :-1]).pow(2).mean()
            )

            # Gray-world color constancy
            r   = J_u[:, 0].mean()
            g   = J_u[:, 1].mean()
            b   = J_u[:, 2].mean()
            mu  = (r + g + b) / 3.0
            L_color = ((r - mu).pow(2) + (g - mu).pow(2) + (b - mu).pow(2) + 1e-8).sqrt()

            # Illumination smoothness (TV on L_bar of unlabeled)
            Lbar_u = pred_unlab['L_bar']
            L_illu = ((Lbar_u[:, :, 1:, :] - Lbar_u[:, :, :-1, :]).abs().mean() +
                      (Lbar_u[:, :, :, 1:] - Lbar_u[:, :, :, :-1]).abs().mean())

            # Neighbor2Neighbor-inspired self-denoising consistency
            mn_u = pred_unlab.get('M_N', None)
            if mn_u is not None:
                J_smooth  = F.avg_pool2d(J_u, 3, stride=1, padding=1)
                L_denoise = (mn_u * (J_u - J_smooth).pow(2)).mean()
            else:
                L_denoise = torch.zeros(1, device=x_unlab.device)

            L_semi = L_spa + L_color + L_illu + L_denoise

        # ------------------------------------------------------------------
        # 7. Optional LPIPS perceptual loss
        # ------------------------------------------------------------------
        L_lpips = torch.zeros(1, device=device)
        if self.use_lpips and self.lpips_fn is not None:
            self.lpips_fn = self.lpips_fn.to(device)
            p = pred['out'].float() * 2.0 - 1.0
            t = target.float()      * 2.0 - 1.0
            L_lpips = self.lpips_fn(p, t).mean()

        # ------------------------------------------------------------------
        # 8. Total weighted loss
        # ------------------------------------------------------------------
        total = (self.lambda_rec  * L_rec  +
                 self.lambda_freq * L_freq +
                 self.lambda_ssim * L_ssim +
                 self.lambda_noise * L_noise +
                 self.lambda_tv   * L_tv)

        if self.use_semi_sup:
            total = total + self.lambda_semi * L_semi

        if self.use_lpips:
            total = total + self.lambda_lpips * L_lpips

        return {
            'total': total,
            'rec':   L_rec,
            'freq':  L_freq,
            'ssim':  L_ssim,
            'noise': L_noise,
            'tv':    L_tv,
            'semi':  L_semi,
            'lpips': L_lpips,
        }
