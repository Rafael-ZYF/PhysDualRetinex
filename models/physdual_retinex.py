"""
PhysDualRetinex -- top-level model and factory function.
"""

import torch
import torch.nn as nn

from .phys_estimator import PhysEstimator
from .dual_domain_block import DualDomainNet


class PhysDualRetinex(nn.Module):
    """
    Physics-guided dual-domain Retinex enhancement network.

    cfg keys
    --------
    channels_list    : list[int]   e.g. [48, 96, 128]
    num_blocks       : list[int]   e.g. [2, 2, 3]
    feat_channels    : int         e.g. 48
    use_noise_branch : bool
    use_fft_branch   : bool
    use_cdaf         : bool
    phys_hidden      : int         (optional, default 32)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.phys_est = PhysEstimator(
            hidden_channels=cfg.get("phys_hidden", 32),
            out_feat_channels=cfg["feat_channels"],
            use_noise_branch=cfg["use_noise_branch"],
        )
        self.dual_net = DualDomainNet(
            in_channels=3,
            channels_list=cfg["channels_list"],
            num_blocks=cfg["num_blocks"],
            feat_channels=cfg["feat_channels"],
            use_noise_branch=cfg["use_noise_branch"],
            use_fft_branch=cfg["use_fft_branch"],
            use_cdaf=cfg["use_cdaf"],
            ffn_expansion=cfg.get("ffn_expansion", 2.66),
        )

    def forward(self, x: torch.Tensor, return_intermediates: bool = False) -> dict:
        L_bar, F_L, I_lu, M_N, F_N = self.phys_est(x)
        delta_R = self.dual_net(I_lu, F_L, M_N, F_N)
        J_hat = torch.clamp(I_lu + delta_R, 0.0, 1.0)

        return {
            "out": J_hat,
            "L_bar": L_bar,
            "I_lu": I_lu,
            "M_N": M_N,
        }


def build_model(cfg: dict) -> PhysDualRetinex:
    """Build a PhysDualRetinex from a config dict containing a 'model' sub-dict."""
    return PhysDualRetinex(cfg["model"])
