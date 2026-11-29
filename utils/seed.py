import os
import json
import random
import torch
import numpy as np
from datetime import datetime


def set_seed(seed: int = 42, deterministic: bool = False):
    """
    Seed all random number generators for reproducibility.

    Args:
        seed          : integer seed value
        deterministic : if True, enable cuDNN deterministic mode (slower but bit-exact)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    else:
        torch.backends.cudnn.benchmark = True


def export_environment(output_path: str) -> dict:
    """
    Export hardware/software environment info to a JSON file.

    Args:
        output_path : destination path for the JSON file

    Returns:
        dict of environment info
    """
    import sys
    import platform

    env = {
        'timestamp':     datetime.now().isoformat(),
        'python':        sys.version,
        'platform':      platform.platform(),
        'torch':         torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version':  torch.version.cuda if torch.cuda.is_available() else None,
        'gpu_count':     torch.cuda.device_count(),
        'gpus':          (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else []
        ),
    }

    try:
        import torchvision
        env['torchvision'] = torchvision.__version__
    except ImportError:
        pass

    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(env, f, indent=2)

    return env
