import os
import torch
import torch.distributed as dist_lib
from functools import wraps


def init_dist():
    """
    Initialize DDP when launched via torchrun (RANK/WORLD_SIZE env vars set),
    otherwise no-op for single-GPU training.

    Returns:
        (local_rank, world_size)
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank       = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        dist_lib.init_process_group(backend='nccl', rank=rank, world_size=world_size)
        return local_rank, world_size
    return 0, 1


def is_dist() -> bool:
    return dist_lib.is_available() and dist_lib.is_initialized()


def get_rank() -> int:
    return dist_lib.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist_lib.get_world_size() if is_dist() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def barrier():
    if is_dist():
        dist_lib.barrier()


def reduce_dict(d: dict, average: bool = True) -> dict:
    """
    Reduce a dict of scalar tensors across all ranks.

    Args:
        d       : dict mapping str -> 0-dim/1-element torch.Tensor or Python scalar
        average : if True, divide the reduced sum by world size

    Returns:
        dict of reduced Python floats
    """
    if not is_dist():
        return d
    world_size = get_world_size()
    with torch.no_grad():
        keys = sorted(d.keys())
        vals = torch.stack([
            d[k] if isinstance(d[k], torch.Tensor) else torch.tensor(d[k])
            for k in keys
        ])
        dist_lib.all_reduce(vals)
        if average:
            vals /= world_size
    return {k: v.item() for k, v in zip(keys, vals)}


def main_only(fn):
    """Decorator: run the decorated function only on rank 0."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if is_main_process():
            return fn(*args, **kwargs)
    return wrapper
