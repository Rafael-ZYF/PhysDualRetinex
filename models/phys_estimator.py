"""
Physics-aware estimator that computes illumination and noise priors
from a low-light input image.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConvBlock(nn.Module):
    """Depthwise-separable convolution block with optional residual."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.dw = nn.Conv2d(c_in, c_in, 3, 1, 1, groups=c_in)
        self.gelu1 = nn.GELU()
        self.pw = nn.Conv2d(c_in, c_out, 1)
        self.gelu2 = nn.GELU()
        if c_in != c_out:
            self.identity = nn.Conv2d(c_in, c_out, 1)
        else:
            self.identity = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gelu1(self.dw(x))
        h = self.gelu2(self.pw(h))
        return h + self.identity(x)


class PhysEstimator(nn.Module):
    """
    Estimates physics-grounded illumination and noise features from a
    low-light RGB image x (Bx3xHxW, values in [0,1]).

    Outputs
    -------
    L_bar  : Bx3xHxW  illumination multiplier (> 0.1)
    F_L    : Bxout_feat_chxHxW  illumination feature map
    I_lu   : Bx3xHxW  pre-illuminated image  x * L_bar
    M_N    : Bx1xHxW  noise mask in [0,1]  (None if use_noise_branch=False)
    F_N    : Bxout_feat_chxHxW noise feature map (None if use_noise_branch=False)
    """

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 32,
        out_feat_channels: int = 48,
        use_noise_branch: bool = True,
    ):
        super().__init__()
        self.use_noise_branch = use_noise_branch
        hc = hidden_channels
        ofc = out_feat_channels

        # --- main encoder ---
        # input: cat(x, L_p, V_p)  -> 5 channels
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_channels + 2, hc, 3, 1, 1),
            nn.GELU(),
        )
        self.body = nn.Sequential(
            DSConvBlock(hc, hc),
            DSConvBlock(hc, hc),
        )

        # --- illumination heads ---
        self.lbar_head = nn.Conv2d(hc, in_channels, 3, 1, 1)
        self.fl_head = nn.Conv2d(hc, ofc, 3, 1, 1)

        # --- noise branch ---
        if use_noise_branch:
            # noise encoder: takes (feat_body, P_amp)
            self.noise_enc = DSConvBlock(hc + 1, hc)
            self.noise_refine = nn.Sequential(
                nn.Conv2d(hc, hc, 3, 1, 1),
                nn.GELU(),
            )
            self.mn_head = nn.Conv2d(hc, 1, 3, 1, 1)
            self.fn_head = nn.Conv2d(hc, ofc, 3, 1, 1)

    # ------------------------------------------------------------------
    @staticmethod
    def _brightness_prior(x: torch.Tensor) -> torch.Tensor:
        """L_p = channel mean, Bx1xHxW."""
        return x.mean(dim=1, keepdim=True)

    @staticmethod
    def _noise_variance_proxy(x: torch.Tensor) -> torch.Tensor:
        """V_p ? local standard deviation, Bx1xHxW."""
        x_pool = F.avg_pool2d(x, 3, 1, 1)
        sq_diff = (x - x_pool) ** 2
        sq_pool = F.avg_pool2d(sq_diff, 3, 1, 1)
        V_p = torch.sqrt(sq_pool.mean(dim=1, keepdim=True) + 1e-6)
        return V_p

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        # --- physics priors (no parameters) ---
        L_p = self._brightness_prior(x)       # Bx1xHxW
        V_p = self._noise_variance_proxy(x)   # Bx1xHxW

        # --- encoder ---
        inp = torch.cat([x, L_p, V_p], dim=1)  # Bx5xHxW
        feat = self.in_conv(inp)                # BxhcxHxW
        feat_body = self.body(feat)             # BxhcxHxW

        # --- illumination outputs ---
        L_bar = F.softplus(self.lbar_head(feat_body)) + 0.1  # Bx3xHxW, > 0.1
        F_L = self.fl_head(feat_body)                        # BxofcxHxW
        I_lu = x * L_bar                                     # Bx3xHxW

        # --- noise branch ---
        if self.use_noise_branch:
            # physics amplification prior
            P_amp = torch.log1p(L_bar.mean(dim=1, keepdim=True)) * V_p  # Bx1xHxW
            noise_feat = self.noise_enc(torch.cat([feat_body, P_amp], dim=1))
            noise_feat = self.noise_refine(noise_feat)
            M_N = torch.sigmoid(self.mn_head(noise_feat))  # Bx1xHxW
            F_N = self.fn_head(noise_feat)                 # BxofcxHxW
        else:
            M_N = None
            F_N = None

        return L_bar, F_L, I_lu, M_N, F_N
