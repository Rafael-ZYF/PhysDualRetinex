"""
SCI: Self-Calibrated Illumination for Low-Light Image Enhancement.
CVPR 2022 -- Ma et al.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SCIStage(nn.Module):
    """
    Single SCI illumination-estimation stage.

    Uses a lightweight CNN to estimate a 3-channel illumination map L,
    then computes the reflectance as x / (L + ?).
    """

    def __init__(self, channels: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = self.net(x)
        return (x / (L + 1e-4)).clamp(0.0, 1.0)


class SCI(nn.Module):
    """
    SCI: Self-Calibrated Illumination (CVPR 2022).

    Multi-stage cascaded enhancement with shared-weight illumination
    estimation.  Each stage estimates an illumination map L and enhances
    the current estimate via Retinex reflectance decomposition:
        x <- clamp(x / (L + ?), 0, 1)

    Parameters
    ----------
    num_stages : int
        Number of cascaded enhancement stages (default 3).
    channels   : int
        Hidden channels in the illumination-estimation CNN (default 16).
    """

    def __init__(self, num_stages: int = 3, channels: int = 16):
        super().__init__()
        self.num_stages = num_stages
        # Shared-weight illumination CNN applied at every stage
        self.illu_net = nn.Sequential(
            nn.Conv2d(3, channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.num_stages):
            L = self.illu_net(x)
            x = (x / (L + 1e-4)).clamp(0.0, 1.0)
        return x

    @classmethod
    def from_pretrained(cls, weight_path: str) -> "SCI":
        model = cls()
        state = torch.load(weight_path, map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        return model
