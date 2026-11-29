import os
import random
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


# ---------------------------------------------------------------------------
# Dataset directory layouts (train_low, train_high, test_low, test_high)
# ---------------------------------------------------------------------------
_DATASET_DIRS = {
    'lol_v1': {
        'train_low':  'our485/low',
        'train_high': 'our485/high',
        'test_low':   'eval15/low',
        'test_high':  'eval15/high',
    },
    'lol_v2_real': {
        'train_low':  'Train/Low',
        'train_high': 'Train/Normal',
        'test_low':   'Test/Low',
        'test_high':  'Test/Normal',
    },
    'lol_v2_syn': {
        'train_low':  'train/low',
        'train_high': 'train/high',
        'test_low':   'test/low',
        'test_high':  'test/high',
    },
}

_IMG_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def _list_images(directory: str) -> List[str]:
    """Return sorted list of image filenames in *directory*."""
    return sorted(
        f for f in os.listdir(directory)
        if os.path.splitext(f)[1].lower() in _IMG_EXTENSIONS
    )


class PairedDataset(Dataset):
    """
    Paired low/high dataset for supervised low-light enhancement training and evaluation.

    Supported datasets (cfg['data']['dataset']):
        - 'lol_v1'      : LOL-v1 (our485 / eval15)
        - 'lol_v2_real' : LOL-v2-Real (Train / Test)
        - 'lol_v2_syn'  : LOL-v2-Synthetic (train / test)
        - 'custom'      : arbitrary dirs via cfg['data']['low_dir'] / cfg['data']['high_dir']

    Args:
        cfg   : full config dict (data section accessed as cfg['data'])
        split : 'train' or 'test'
    """

    def __init__(self, cfg: dict, split: str = 'train'):
        super().__init__()
        self.split      = split
        data_cfg        = cfg['data']
        dataset_name    = data_cfg.get('dataset', 'custom')
        self.patch_size = data_cfg.get('patch_size', 256)
        self.augment    = data_cfg.get('augment', True) and (split == 'train')

        root = data_cfg.get('root', '')

        if dataset_name == 'custom':
            if split == 'train':
                self.low_dir  = data_cfg['low_dir']
                self.high_dir = data_cfg['high_dir']
            else:
                self.low_dir  = data_cfg.get('test_low_dir',  data_cfg['low_dir'])
                self.high_dir = data_cfg.get('test_high_dir', data_cfg['high_dir'])
        elif dataset_name in _DATASET_DIRS:
            dirs = _DATASET_DIRS[dataset_name]
            prefix_low  = 'train_low'  if split == 'train' else 'test_low'
            prefix_high = 'train_high' if split == 'train' else 'test_high'
            self.low_dir  = os.path.join(root, dirs[prefix_low])
            self.high_dir = os.path.join(root, dirs[prefix_high])
        else:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                f"Choose from {list(_DATASET_DIRS.keys())} or 'custom'."
            )

        self.low_files  = _list_images(self.low_dir)
        self.high_files = _list_images(self.high_dir)

        if len(self.low_files) != len(self.high_files):
            raise ValueError(
                f"Mismatch: {len(self.low_files)} low images vs "
                f"{len(self.high_files)} high images in {self.low_dir} / {self.high_dir}"
            )

        # Anti-data-leak check for standard datasets where test dirs are known
        if split == 'train' and dataset_name in _DATASET_DIRS and root:
            dirs = _DATASET_DIRS[dataset_name]
            test_low_dir = os.path.join(root, dirs['test_low'])
            if os.path.isdir(test_low_dir):
                test_files = _list_images(test_low_dir)
                self._check_no_leak(self.low_files, test_files)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.low_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        low_path  = os.path.join(self.low_dir,  self.low_files[idx])
        high_path = os.path.join(self.high_dir, self.high_files[idx])

        low  = self._load_img(low_path)
        high = self._load_img(high_path)

        if self.split == 'train':
            low, high = self._random_crop(low, high)
            if self.augment:
                if random.random() > 0.5:
                    low  = low.flip(-1)
                    high = high.flip(-1)
                if random.random() > 0.5:
                    low  = low.flip(-2)
                    high = high.flip(-2)

        return low, high

    @classmethod
    def get_test_dataset(cls, cfg: dict) -> 'PairedDataset':
        """Convenience factory for the test split."""
        return cls(cfg, split='test')

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_img(self, path: str) -> torch.Tensor:
        """Load image at *path* and return float32 Tensor[3,H,W] in [0,1]."""
        img = Image.open(path).convert('RGB')
        arr = np.array(img, dtype=np.float32) / 255.0   # HxWx3
        return torch.from_numpy(arr.transpose(2, 0, 1))  # 3xHxW

    def _pil_resize(self, img: Image.Image, h: int, w: int) -> Image.Image:
        return img.resize((w, h), Image.BICUBIC)

    def _random_crop(
        self,
        low: torch.Tensor,
        high: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply identical random crop to a low/high pair."""
        _, H, W = low.shape
        ps = self.patch_size

        if H < ps or W < ps:
            # Pad (reflect) if smaller than patch
            pad_h = max(0, ps - H)
            pad_w = max(0, ps - W)
            import torch.nn.functional as F_nn
            low  = F_nn.pad(low.unsqueeze(0),  (0, pad_w, 0, pad_h), mode='reflect').squeeze(0)
            high = F_nn.pad(high.unsqueeze(0), (0, pad_w, 0, pad_h), mode='reflect').squeeze(0)
            _, H, W = low.shape

        top  = random.randint(0, H - ps)
        left = random.randint(0, W - ps)
        low  = low[:,  top:top + ps, left:left + ps]
        high = high[:, top:top + ps, left:left + ps]
        return low, high

    def _check_no_leak(
        self,
        train_names: List[str],
        test_names:  List[str],
    ) -> None:
        """Raise ValueError if any filename appears in both sets."""
        overlap = set(train_names) & set(test_names)
        if overlap:
            raise ValueError(
                f"Data leak detected! {len(overlap)} file(s) appear in both "
                f"train and test sets: {sorted(overlap)[:5]}"
            )
