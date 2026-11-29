"""
Zero-DCE: Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement.
CVPR 2020 -- Guo et al.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroDCE(nn.Module):
    """
    Zero-DCE network (CVPR 2020).

    Architecture
    ------------
    7-layer CNN with skip connections, all 32-filter, 3x3 convolutions.
    The skip pattern is:
      e1 = relu(conv1(x))             3  -> 32
      e2 = relu(conv2(e1))            32 -> 32
      e3 = relu(conv3(e2))            32 -> 32
      e4 = relu(conv4(e3))            32 -> 32
      e5 = relu(conv5(cat(e3, e4)))   64 -> 32
      e6 = relu(conv6(cat(e2, e5)))   64 -> 32
      A  = tanh(conv7(cat(e1, e6)))   64 -> 24

    The 24-channel output encodes 8 sets of 3-channel alpha maps.
    Enhancement applies the quadratic curve x <- x + ??x?(1?x) iteratively.
    """

    def __init__(self, num_iterations: int = 8, num_filters: int = 32):
        super().__init__()
        self.num_iterations = num_iterations
        nf = num_filters

        self.conv1 = nn.Conv2d(3, nf, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.conv6 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.conv7 = nn.Conv2d(nf * 2, 3 * num_iterations, 3, 1, 1)

    def enhance_image(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """Apply iterative curve enhancement: x <- x + ??x?(1?x)."""
        for i in range(self.num_iterations):
            alpha = A[:, 3 * i : 3 * i + 3, :, :]
            x = x + alpha * x * (1.0 - x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = F.relu(self.conv1(x))
        e2 = F.relu(self.conv2(e1))
        e3 = F.relu(self.conv3(e2))
        e4 = F.relu(self.conv4(e3))
        e5 = F.relu(self.conv5(torch.cat([e3, e4], dim=1)))
        e6 = F.relu(self.conv6(torch.cat([e2, e5], dim=1)))
        A = torch.tanh(self.conv7(torch.cat([e1, e6], dim=1)))
        out = self.enhance_image(x, A)
        return out.clamp(0.0, 1.0)

    @classmethod
    def from_pretrained(cls, weight_path: str) -> "ZeroDCE":
        model = cls()
        state = torch.load(weight_path, map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        return model
