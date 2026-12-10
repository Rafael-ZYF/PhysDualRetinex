"""
Dual-domain processing blocks for PhysDual-Retinex:
  ChannelLayerNorm, GDFN, IMFB, NGSB, CDAF, INDDBlock, DualDomainNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class ChannelLayerNorm(nn.Module):
    """LayerNorm applied over the channel dimension of a BxCxHxW tensor."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------
# Feed-forward network
# ---------------------------------------------------------------------------

class GDFN(nn.Module):
    """Gated Depthwise-separable Feed-Forward Network (Restormer-style)."""

    def __init__(self, channels: int, ffn_expansion_factor: float = 2.66):
        super().__init__()
        hidden = int(channels * ffn_expansion_factor)
        self.proj_in = nn.Conv2d(channels, hidden * 2, 1, bias=False)
        self.dw_conv = nn.Conv2d(
            hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=False
        )
        self.proj_out = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        h = self.dw_conv(h)
        x1, x2 = h.chunk(2, dim=1)
        return self.proj_out(x1 * F.gelu(x2))


# ---------------------------------------------------------------------------
# Illumination-Modulated Frequency Branch
# ---------------------------------------------------------------------------

class IMFB(nn.Module):
    """
    Illumination-Modulated Frequency Branch.

    Modulates the FFT amplitude of x with illumination features F_L, then
    refines the phase with a parameter-free 1x1 conv (size-agnostic).

    All rfft2/irfft2 calls run in fp32 inside a no-amp context to avoid
    cuFFT errors on non-power-of-2 spatial sizes (e.g. 400x600).
    """

    def __init__(self, channels: int, feat_channels: int):
        super().__init__()
        self.gamma_proj = nn.Conv2d(feat_channels, channels, 1)
        self.beta_proj = nn.Conv2d(feat_channels, channels, 1)
        # 1x1 conv over stacked real/imag unit-phase maps -- size-agnostic
        self.phase_refine = nn.Conv2d(channels * 2, channels * 2, 1)

    def forward(self, x: torch.Tensor, F_L_aligned: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        orig_dtype = x.dtype
        device_type = "cuda" if x.is_cuda else "cpu"

        gamma_A = self.gamma_proj(F_L_aligned)  # BxCxHxW
        beta_A = self.beta_proj(F_L_aligned)    # BxCxHxW

        with torch.amp.autocast(device_type=device_type, enabled=False):
            x32 = x.float()
            X_fft = torch.fft.rfft2(x32)              # BxCxHx(W//2+1) complex64
            H_f, W_f = X_fft.shape[2], X_fft.shape[3]

            A = torch.sqrt(X_fft.real ** 2 + X_fft.imag ** 2 + 1e-8)
            pr = X_fft.real / A   # unit-phase real component
            pi_ = X_fft.imag / A  # unit-phase imag component

            # Resize modulation maps to freq-domain spatial size
            g = F.interpolate(
                gamma_A.float(), (H_f, W_f), mode="bilinear", align_corners=False
            )
            b = F.interpolate(
                beta_A.float(), (H_f, W_f), mode="bilinear", align_corners=False
            )
            A_new = A * (1.0 + torch.tanh(g)) + b

            # Phase residual via explicit fp32 1x1 conv
            pr_w = self.phase_refine.weight.float()
            pr_b = (
                self.phase_refine.bias.float()
                if self.phase_refine.bias is not None
                else None
            )
            phase_in = torch.cat([pr, pi_], dim=1)  # Bx2CxH_fxW_f
            d = F.conv2d(phase_in, pr_w, pr_b)
            pr2 = pr + d[:, :C]
            pi2 = pi_ + d[:, C:]
            pn = torch.sqrt(pr2 ** 2 + pi2 ** 2 + 1e-8)
            pr2 = pr2 / pn
            pi2 = pi2 / pn

            X_new = torch.complex(A_new * pr2, A_new * pi2)
            x_freq = torch.fft.irfft2(X_new, s=(H, W))

        return x_freq.to(orig_dtype)


# ---------------------------------------------------------------------------
# Noise-Gated Spatial Branch
# ---------------------------------------------------------------------------

class NGSB(nn.Module):
    """
    Noise-Gated Spatial Branch.

    Decomposes x into low-frequency (blurred) and high-frequency components.
    When a noise branch is available, gates out noise from the high-frequency
    component using estimated noise features and mask.
    """

    def __init__(self, channels: int, feat_channels: int, use_noise_branch: bool = True):
        super().__init__()
        self.use_noise_branch = use_noise_branch

        # Gaussian-ish blur via depthwise 5x5 conv, initialised to uniform 1/25
        self.dw_blur = nn.Conv2d(channels, channels, 5, 1, 2, groups=channels, bias=False)
        nn.init.constant_(self.dw_blur.weight, 1.0 / 25)

        if use_noise_branch:
            self.noise_gate = nn.Conv2d(channels + feat_channels, channels, 1)

        self.spatial_refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        F_N_aligned: torch.Tensor = None,
        M_N_aligned: torch.Tensor = None,
    ) -> torch.Tensor:
        x_low = self.dw_blur(x)
        x_high = x - x_low

        if (
            self.use_noise_branch
            and F_N_aligned is not None
            and M_N_aligned is not None
        ):
            G_N = torch.sigmoid(
                self.noise_gate(torch.cat([x_high, F_N_aligned], dim=1))
            ) * M_N_aligned
            x_filtered = x_low + (1.0 - G_N) * x_high
        else:
            x_filtered = x  # identity when no noise branch

        return self.spatial_refine(x_filtered)


# ---------------------------------------------------------------------------
# Cross-Domain Adaptive Fusion
# ---------------------------------------------------------------------------

class CDAF(nn.Module):
    """
    Cross-Domain Adaptive Fusion.

    Predicts a per-pixel blending weight W from physics features, then
    returns W * x_freq + (1-W) * x_spa.
    """

    def __init__(self, channels: int, feat_channels: int, use_cdaf: bool = True):
        super().__init__()
        self.use_cdaf = use_cdaf
        if use_cdaf:
            in_ch = feat_channels + 1  # F_L (feat_channels) + M_N (1)
            mid = max(channels // 4, 8)
            self.weight_pred = nn.Sequential(
                nn.Conv2d(in_ch, mid, 1),
                nn.GELU(),
                nn.Conv2d(mid, 1, 1),
                nn.Sigmoid(),
            )
        else:
            self.merge = nn.Conv2d(channels * 2, channels, 1)

    def forward(
        self,
        x_freq: torch.Tensor,
        x_spa: torch.Tensor,
        F_L_aligned: torch.Tensor = None,
        M_N_aligned: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.use_cdaf:
            if F_L_aligned is not None and M_N_aligned is not None:
                W = self.weight_pred(torch.cat([F_L_aligned, M_N_aligned], dim=1))
            else:
                W = torch.full_like(x_freq[:, :1], 0.5)
            return W * x_freq + (1.0 - W) * x_spa
        else:
            return self.merge(torch.cat([x_freq, x_spa], dim=1))


# ---------------------------------------------------------------------------
# INDD Block
# ---------------------------------------------------------------------------

class INDDBlock(nn.Module):
    """
    Illumination-Noise Dual-Domain Block.

    Sub-layer 1: parallel IMFB (frequency) + NGSB (spatial) fused by CDAF,
                 or just NGSB when use_fft_branch=False.
    Sub-layer 2: GDFN feed-forward network.
    Both sub-layers use pre-norm (ChannelLayerNorm) and residual connections.
    """

    def __init__(
        self,
        channels: int,
        feat_channels: int,
        use_noise_branch: bool = True,
        use_fft_branch: bool = True,
        use_cdaf: bool = True,
        ffn_expansion: float = 2.66,
    ):
        super().__init__()
        self.use_fft_branch = use_fft_branch

        self.norm1 = ChannelLayerNorm(channels)
        if use_fft_branch:
            self.imfb = IMFB(channels, feat_channels)
        self.ngsb = NGSB(channels, feat_channels, use_noise_branch)
        if use_fft_branch:
            self.cdaf = CDAF(channels, feat_channels, use_cdaf)
        else:
            self.spa_proj = nn.Conv2d(channels, channels, 1)

        self.norm2 = ChannelLayerNorm(channels)
        self.gdfn = GDFN(channels, ffn_expansion_factor=ffn_expansion)

    def forward(
        self,
        x: torch.Tensor,
        F_L_aligned: torch.Tensor,
        M_N_aligned: torch.Tensor,
        F_N_aligned: torch.Tensor,
    ) -> torch.Tensor:
        # --- sub-layer 1: dual-domain mixing ---
        h = self.norm1(x)
        if self.use_fft_branch:
            x_freq = self.imfb(h, F_L_aligned)
            x_spa = self.ngsb(h, F_N_aligned, M_N_aligned)
            h = self.cdaf(x_freq, x_spa, F_L_aligned, M_N_aligned)
        else:
            h = self.ngsb(h, F_N_aligned, M_N_aligned)
            h = self.spa_proj(h)
        x = x + h

        # --- sub-layer 2: FFN ---
        h = self.gdfn(self.norm2(x))
        return x + h


# ---------------------------------------------------------------------------
# Dual-Domain U-Net
# ---------------------------------------------------------------------------

class DualDomainNet(nn.Module):
    """
    3-level U-Net whose blocks are INDDBlocks.

    Pads input to a multiple of 8 (reflect-pad) before processing, crops
    output back to the original HxW.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels_list=(48, 96, 128),
        num_blocks=(2, 2, 3),
        feat_channels: int = 48,
        use_noise_branch: bool = True,
        use_fft_branch: bool = True,
        use_cdaf: bool = True,
        ffn_expansion: float = 2.66,
    ):
        super().__init__()
        C = list(channels_list)
        N = len(C)  # 3

        # Encoder input projection
        self.in_conv = nn.Conv2d(in_channels, C[0], 3, 1, 1)

        # Encoder blocks
        self.enc_blocks = nn.ModuleList()
        for lvl in range(N):
            self.enc_blocks.append(
                nn.ModuleList(
                    [
                        INDDBlock(
                            C[lvl], feat_channels,
                            use_noise_branch, use_fft_branch, use_cdaf,
                            ffn_expansion=ffn_expansion,
                        )
                        for _ in range(num_blocks[lvl])
                    ]
                )
            )

        # Downsamples (N-1 = 2)
        self.downsamples = nn.ModuleList(
            [nn.Conv2d(C[i], C[i + 1], 2, stride=2) for i in range(N - 1)]
        )

        # Decoder: upsamples, skip merges, dec blocks (N-1 = 2 levels)
        self.upsamples = nn.ModuleList(
            [nn.ConvTranspose2d(C[i + 1], C[i], 2, stride=2) for i in range(N - 1)]
        )
        self.skip_convs = nn.ModuleList(
            [nn.Conv2d(C[i] * 2, C[i], 1) for i in range(N - 1)]
        )
        self.dec_blocks = nn.ModuleList()
        for lvl in range(N - 1):
            self.dec_blocks.append(
                nn.ModuleList(
                    [
                        INDDBlock(
                            C[lvl], feat_channels,
                            use_noise_branch, use_fft_branch, use_cdaf,
                            ffn_expansion=ffn_expansion,
                        )
                        for _ in range(num_blocks[lvl])
                    ]
                )
            )

        self.out_conv = nn.Conv2d(C[0], in_channels, 3, 1, 1)

    # ------------------------------------------------------------------
    @staticmethod
    def _pad8(x: torch.Tensor):
        B, C, H, W = x.shape
        ph = (8 - H % 8) % 8
        pw = (8 - W % 8) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return x, H, W

    @staticmethod
    def _align(feat: torch.Tensor, H: int, W: int):
        if feat is None:
            return None
        if feat.shape[2] == H and feat.shape[3] == W:
            return feat
        return F.interpolate(feat, (H, W), mode="bilinear", align_corners=False)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        F_L: torch.Tensor,
        M_N: torch.Tensor,
        F_N: torch.Tensor,
    ) -> torch.Tensor:
        x, H0, W0 = self._pad8(x)
        N = len(self.enc_blocks)  # 3

        skips = []
        h = self.in_conv(x)

        # Encoder (levels 0, 1)
        for i in range(N - 1):
            hH, hW = h.shape[2], h.shape[3]
            fl = self._align(F_L, hH, hW)
            mn = self._align(M_N, hH, hW)
            fn = self._align(F_N, hH, hW)
            for blk in self.enc_blocks[i]:
                h = blk(h, fl, mn, fn)
            skips.append(h)
            h = self.downsamples[i](h)

        # Bottleneck (level 2)
        hH, hW = h.shape[2], h.shape[3]
        fl = self._align(F_L, hH, hW)
        mn = self._align(M_N, hH, hW)
        fn = self._align(F_N, hH, hW)
        for blk in self.enc_blocks[N - 1]:
            h = blk(h, fl, mn, fn)

        # Decoder (levels 1 -> 0)
        for i in range(N - 2, -1, -1):
            h = self.upsamples[i](h)
            sk = skips[i]
            if h.shape[2:] != sk.shape[2:]:
                h = F.interpolate(h, sk.shape[2:], mode="bilinear", align_corners=False)
            h = self.skip_convs[i](torch.cat([h, sk], dim=1))
            hH, hW = h.shape[2], h.shape[3]
            fl = self._align(F_L, hH, hW)
            mn = self._align(M_N, hH, hW)
            fn = self._align(F_N, hH, hW)
            for blk in self.dec_blocks[i]:
                h = blk(h, fl, mn, fn)

        h = self.out_conv(h)
        return h[:, :, :H0, :W0]
