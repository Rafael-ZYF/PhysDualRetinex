import os
import random
from typing import Optional, Set

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class UnpairedDataset(Dataset):
    """
    Unpaired low-light image dataset for semi-supervised training or standalone evaluation.

    Args:
        low_dir          : Directory containing low-light images.
        patch_size       : Random crop size used during training (ignored when is_eval=True).
        augment          : Whether to apply random flips (auto-disabled when is_eval=True).
        known_test_files : Optional set of filenames that must NOT appear in this dataset
                           (anti-data-leak guard).
        is_eval          : When True, return full-resolution images without cropping/flipping.
    """

    EXTENSIONS: Set[str] = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

    def __init__(
        self,
        low_dir:          str,
        patch_size:       int           = 256,
        augment:          bool          = True,
        known_test_files: Optional[Set[str]] = None,
        is_eval:          bool          = False,
    ):
        self.low_dir    = low_dir
        self.patch_size = patch_size
        self.augment    = augment and not is_eval
        self.is_eval    = is_eval

        self.files = sorted(
            f for f in os.listdir(low_dir)
            if os.path.splitext(f)[1].lower() in self.EXTENSIONS
        )

        if known_test_files:
            overlap = set(self.files) & known_test_files
            if overlap:
                raise ValueError(
                    f"Test-set leak detected in UnpairedDataset: "
                    f"{len(overlap)} file(s) overlap with known test files: "
                    f"{sorted(overlap)[:5]}"
                )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = os.path.join(self.low_dir, self.files[idx])
        img  = Image.open(path).convert('RGB')
        arr  = np.array(img, dtype=np.float32) / 255.0
        img  = torch.from_numpy(arr.transpose(2, 0, 1))  # 3xHxW

        if not self.is_eval and self.patch_size:
            C, H, W = img.shape
            ps      = self.patch_size
            if H < ps or W < ps:
                import torch.nn.functional as F_nn
                pad_h = max(0, ps - H)
                pad_w = max(0, ps - W)
                mode = 'reflect' if (pad_h < H and pad_w < W) else 'replicate'
                img = F_nn.pad(img.unsqueeze(0), (0, pad_w, 0, pad_h), mode=mode).squeeze(0)
                _, H, W = img.shape
            top  = random.randint(0, H - ps)
            left = random.randint(0, W - ps)
            img  = img[:, top:top + ps, left:left + ps]

        if self.augment:
            if random.random() > 0.5:
                img = img.flip(-1)   # horizontal flip
            if random.random() > 0.5:
                img = img.flip(-2)   # vertical flip

        return img
