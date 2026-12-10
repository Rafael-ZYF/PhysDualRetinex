#!/usr/bin/env python3
"""
PhysDual-Retinex -- Training Entry Point
Supports: single-GPU, torchrun DDP, bf16/fp32 AMP, EMA, resume, --smoke-test.

Usage:
  Single-GPU:  CUDA_VISIBLE_DEVICES=0 python train.py --config configs/ablation_A4_semi.yaml
  DDP:         CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py --config ...
  Smoke test:  python train.py --config configs/ablation_A4_semi.yaml --smoke-test
  Resume:      python train.py --config ... --resume checkpoints/ablation_A4/latest.pth
"""
import os, sys, argparse, json, math, time, csv, gc, subprocess
from pathlib import Path
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.cuda.amp import GradScaler

import yaml

# Project imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import build_model
from losses import PhysDualLoss
from datasets import PairedDataset, UnpairedDataset
from utils.dist import init_dist, is_main_process, get_rank, get_world_size, barrier, reduce_dict
from utils.seed import set_seed, export_environment


# ---------------------------------------------------------------------------
# EMA helper
# ---------------------------------------------------------------------------
class EMA:
    """Exponential Moving Average of model weights."""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: dict = {}
        self.backup: dict = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()

    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_((1.0 - self.decay) * param.data.detach())

    def apply_shadow(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()


# ---------------------------------------------------------------------------
# Smoke-test dataset: 4 random 64x64 images
# ---------------------------------------------------------------------------
class SmokeDataset(torch.utils.data.Dataset):
    def __init__(self, n=4, size=64):
        self.n = n
        self.size = size

    def __len__(self): return self.n

    def __getitem__(self, idx):
        torch.manual_seed(idx)
        low  = torch.rand(3, self.size, self.size)
        high = torch.clamp(low + torch.rand(3, self.size, self.size) * 0.3, 0, 1)
        return low, high


# ---------------------------------------------------------------------------
# LR scheduler
# ---------------------------------------------------------------------------
def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    sched_name = cfg.get('scheduler', 'cosine')
    epochs     = cfg.get('epochs', 400)
    warmup_ep  = cfg.get('warmup_epochs', 20)
    min_lr     = cfg.get('min_lr', 1e-6)
    base_lr    = cfg.get('lr', 2e-4)

    total_steps  = epochs * steps_per_epoch
    warmup_steps = warmup_ep * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        if sched_name == 'cosine':
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            cos_val  = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr / base_lr + (1.0 - min_lr / base_lr) * cos_val
        return 1.0  # constant

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, model: nn.Module, optimizer=None, scheduler=None):
    state = torch.load(path, map_location='cpu')
    # Unwrap DDP state if needed
    raw = state.get('model', state.get('state_dict', state))
    new_raw = {}
    for k, v in raw.items():
        new_raw[k.replace('module.', '')] = v
    missing, unexpected = model.load_state_dict(new_raw, strict=False)
    if missing:    print(f"  Missing keys ({len(missing)}): {missing[:3]}...")
    if unexpected: print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:3]}...")
    start_epoch = state.get('epoch', 0)
    best_psnr   = state.get('best_psnr', 0.0)
    if optimizer and 'optimizer' in state:
        optimizer.load_state_dict(state['optimizer'])
    if scheduler and 'scheduler' in state:
        scheduler.load_state_dict(state['scheduler'])
    return start_epoch, best_psnr


# ---------------------------------------------------------------------------
# Validation loop (runs on rank-0 only during DDP)
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model: nn.Module, loader, device: str, use_gt_mean: bool = False):
    from utils.metrics import compute_psnr, compute_ssim
    model.eval()
    total_psnr = total_ssim = n = 0
    for low, high in loader:
        low, high = low.to(device), high.to(device)
        pred = model(low)
        out  = pred['out'] if isinstance(pred, dict) else pred
        for i in range(out.shape[0]):
            total_psnr += compute_psnr(out[i], high[i], gt_mean=use_gt_mean)
            total_ssim += compute_ssim(out[i], high[i], gt_mean=use_gt_mean)
            n += 1
    model.train()
    return {'psnr': total_psnr / max(n, 1), 'ssim': total_ssim / max(n, 1)}


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='PhysDual-Retinex Training')
    parser.add_argument('--config',      required=True,       help='Path to YAML config')
    parser.add_argument('--resume',      default=None,        help='Checkpoint to resume from')
    parser.add_argument('--smoke-test',  action='store_true', help='Quick 2-step test with synthetic data')
    parser.add_argument('--no-validate', action='store_true', help='Skip validation during training')
    parser.add_argument('--no-visualize', action='store_true', help='Skip post-training curves and comparison images')
    args = parser.parse_args()

    # -- Init distributed --------------------------------------------------
    local_rank, world_size = init_dist()
    is_main = is_main_process()

    # -- Load config -------------------------------------------------------
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    exp_name   = cfg['experiment']['name']
    output_dir = cfg['experiment']['output_dir']
    seed       = cfg['experiment'].get('seed', 42)
    t_cfg      = cfg['training']
    d_cfg      = cfg['data']

    # In smoke-test mode, override heavy settings
    if args.smoke_test:
        t_cfg['epochs']        = 1
        t_cfg['save_every']    = 1
        t_cfg['eval_every']    = 1
        t_cfg['log_every']     = 1
        t_cfg['warmup_epochs'] = 0
        output_dir             = os.path.join(output_dir, '_smoke')
        exp_name               = exp_name + '_smoke'

    set_seed(seed + get_rank())
    if is_main:
        os.makedirs(output_dir, exist_ok=True)
        export_environment(os.path.join(output_dir, 'environment.json'))
        with open(os.path.join(output_dir, 'config.yaml'), 'w') as f:
            yaml.dump(cfg, f)

    # -- Device ------------------------------------------------------------
    if torch.cuda.is_available():
        device = f'cuda:{local_rank}'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    if is_main:
        print(f"[rank {get_rank()}] device={device}  world_size={world_size}")

    # -- Build model -------------------------------------------------------
    model = build_model(cfg).to(device)

    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=False
        )

    # -- Loss --------------------------------------------------------------
    criterion = PhysDualLoss(cfg.get('loss', {})).to(device)

    # -- Optimizer --------------------------------------------------------
    lr = float(t_cfg.get('lr', 2e-4))
    wd = float(t_cfg.get('weight_decay', 1e-4))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.999))

    # -- Datasets ---------------------------------------------------------
    if args.smoke_test:
        train_ds = SmokeDataset(n=4, size=64)
        val_ds   = SmokeDataset(n=4, size=64)
    else:
        train_ds = PairedDataset(cfg, split='train')
        val_ds   = PairedDataset(cfg, split='test')

    train_sampler = None
    if world_size > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_ds, shuffle=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=d_cfg.get('batch_size', 8) if not args.smoke_test else 2,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=d_cfg.get('num_workers', 4) if not args.smoke_test else 0,
        pin_memory=device.startswith('cuda'),
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    steps_per_epoch = len(train_loader)
    total_epochs    = t_cfg.get('epochs', 400)

    # -- Scheduler --------------------------------------------------------
    scheduler = build_scheduler(optimizer, t_cfg, steps_per_epoch)

    # -- AMP scaler -------------------------------------------------------
    use_amp   = t_cfg.get('use_amp', True) and device.startswith('cuda')
    amp_dtype = torch.bfloat16 if t_cfg.get('amp_dtype', 'bfloat16') == 'bfloat16' else torch.float16
    scaler    = GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    # -- EMA --------------------------------------------------------------
    use_ema  = t_cfg.get('use_ema', True)
    raw_model = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    ema      = EMA(raw_model, t_cfg.get('ema_decay', 0.999)) if use_ema else None

    # -- Semi-supervised unlabeled loader ---------------------------------
    semi_loader = None
    semi_iter   = None
    if cfg.get('loss', {}).get('use_semi_sup', False) and not args.smoke_test:
        unlab_dir = d_cfg.get('unlabeled_dir', '')
        if unlab_dir and os.path.isdir(unlab_dir):
            unlab_ds   = UnpairedDataset(unlab_dir, patch_size=d_cfg.get('patch_size', 256))
            semi_loader = DataLoader(unlab_ds, batch_size=d_cfg.get('batch_size', 8),
                                     shuffle=True, num_workers=d_cfg.get('num_workers', 4),
                                     pin_memory=device.startswith('cuda'), drop_last=True)
            if is_main:
                print(f"Semi-supervised unlabeled set: {len(unlab_ds)} images")
        else:
            if is_main:
                print("Warning: use_semi_sup=True but unlabeled_dir not found -- skipping semi loss")

    # -- Resume -----------------------------------------------------------
    start_epoch = 0
    best_psnr   = 0.0
    if args.resume and os.path.isfile(args.resume):
        if is_main: print(f"Resuming from {args.resume}")
        start_epoch, best_psnr = load_checkpoint(args.resume, raw_model, optimizer, scheduler)
        if is_main: print(f"  Resumed at epoch {start_epoch}, best PSNR={best_psnr:.2f}")

    # Record every epoch, independently of the console logging interval.
    history_path = os.path.join(output_dir, 'history.csv')
    history_fields = ['epoch', 'total', 'rec', 'freq', 'ssim', 'noise', 'tv',
                      'semi', 'lpips', 'lr', 'val_psnr', 'val_ssim']
    if is_main:
        if start_epoch == 0:
            with open(history_path, 'w', newline='') as f:
                csv.DictWriter(f, fieldnames=history_fields).writeheader()
        elif not os.path.isfile(history_path):
            print(f"Warning: no history.csv for resumed run; curve starts at epoch {start_epoch + 1}")
            with open(history_path, 'w', newline='') as f:
                csv.DictWriter(f, fieldnames=history_fields).writeheader()
        else:
            with open(history_path, newline='') as f:
                previous = list(csv.DictReader(f))
            previous = [row for row in previous if int(row['epoch']) <= start_epoch]
            with open(history_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=history_fields)
                writer.writeheader()
                writer.writerows(previous)

    # -- Training loop -----------------------------------------------------
    clip_grad   = float(t_cfg.get('clip_grad', 0.5))
    save_every  = t_cfg.get('save_every', 50)
    eval_every  = t_cfg.get('eval_every', 10)
    log_every   = t_cfg.get('log_every', 50)
    global_step = start_epoch * steps_per_epoch

    if is_main:
        print(f"\n{'='*60}")
        print(f"Experiment: {exp_name}")
        params = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(f"Parameters: {params:.3f}M")
        print(f"Train samples: {len(train_ds)}  |  Val samples: {len(val_ds)}")
        print(f"Training: {total_epochs} epochs x {steps_per_epoch} steps")
        print(f"AMP: {use_amp} ({amp_dtype.__name__ if hasattr(amp_dtype,'__name__') else amp_dtype})")
        print(f"{'='*60}\n")

    smoke_steps = 2  # only 2 optimization steps in smoke mode
    model.train()

    for epoch in range(start_epoch, total_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_losses = {}
        t0 = time.time()

        for step_in_epoch, (low, high) in enumerate(train_loader):
            # In smoke-test mode: only run 2 steps
            if args.smoke_test and step_in_epoch >= smoke_steps:
                break

            low  = low.to(device, non_blocking=True)
            high = high.to(device, non_blocking=True)

            # Optionally get unlabeled batch for semi-supervised
            x_unlab = pred_unlab = None
            if semi_loader is not None:
                if semi_iter is None:
                    semi_iter = iter(semi_loader)
                try:
                    x_unlab = next(semi_iter).to(device, non_blocking=True)
                except StopIteration:
                    semi_iter = iter(semi_loader)
                    x_unlab = next(semi_iter).to(device, non_blocking=True)

            # -- Forward --------------------------------------------------
            optimizer.zero_grad(set_to_none=True)
            ctx_dtype = amp_dtype if use_amp else torch.float32
            with torch.amp.autocast(device_type=device.split(':')[0],
                                    dtype=ctx_dtype, enabled=use_amp):
                pred = model(low, return_intermediates=True)
                if x_unlab is not None:
                    pred_unlab = model(x_unlab, return_intermediates=True)
                loss_dict = criterion(pred, high, x_unlab=x_unlab, pred_unlab=pred_unlab)
                loss = loss_dict['total']

            # -- Backward -------------------------------------------------
            if use_amp and amp_dtype == torch.float16:
                scaler.scale(loss).backward()
                if clip_grad > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if clip_grad > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()

            scheduler.step()

            if use_ema:
                ema.update(raw_model)

            global_step += 1

            # Accumulate losses
            for k, v in loss_dict.items():
                val = v.item() if isinstance(v, torch.Tensor) else float(v)
                epoch_losses[k] = epoch_losses.get(k, 0.0) + val

        # -- Epoch-level logging -------------------------------------------
        n_steps = min(step_in_epoch + 1, smoke_steps if args.smoke_test else steps_per_epoch)
        avg_losses = {k: v / max(n_steps, 1) for k, v in epoch_losses.items()}

        if is_main and (epoch % log_every == 0 or args.smoke_test):
            lr_now = optimizer.param_groups[0]['lr']
            loss_str = '  '.join(f"{k}={v:.4f}" for k, v in avg_losses.items())
            elapsed  = time.time() - t0
            print(f"[Ep {epoch+1:04d}/{total_epochs}]  {loss_str}  lr={lr_now:.2e}  t={elapsed:.1f}s")

        # -- Periodic checkpoint -------------------------------------------
        if is_main and ((epoch + 1) % save_every == 0 or args.smoke_test):
            ckpt = {
                'epoch':      epoch + 1,
                'model':      raw_model.state_dict(),
                'optimizer':  optimizer.state_dict(),
                'scheduler':  scheduler.state_dict(),
                'best_psnr':  best_psnr,
                'config':     cfg,
            }
            save_checkpoint(ckpt, os.path.join(output_dir, 'latest.pth'))

        # -- Validation & best checkpoint ----------------------------------
        val_metrics = None
        if is_main and not args.no_validate and (
                (epoch + 1) % eval_every == 0 or args.smoke_test):
            # Apply EMA weights for evaluation
            if use_ema:
                ema.apply_shadow(raw_model)
            val_metrics = validate(raw_model, val_loader, device,
                                   use_gt_mean=cfg.get('eval', {}).get('gt_mean', False))
            if use_ema:
                ema.restore(raw_model)

            psnr_val = val_metrics['psnr']
            ssim_val = val_metrics['ssim']
            print(f"  Val  PSNR={psnr_val:.2f}  SSIM={ssim_val:.4f}")

            if psnr_val > best_psnr:
                best_psnr = psnr_val
                ckpt_best = {
                    'epoch':     epoch + 1,
                    'model':     raw_model.state_dict(),
                    'best_psnr': best_psnr,
                    'config':    cfg,
                }
                if use_ema:
                    ckpt_best['ema_shadow'] = ema.shadow
                save_checkpoint(ckpt_best, os.path.join(output_dir, 'best.pth'))
                print(f"  [BEST] New best PSNR={best_psnr:.2f} -> saved best.pth")

        if is_main:
            row = {'epoch': epoch + 1, 'lr': optimizer.param_groups[0]['lr'],
                   **{key: avg_losses.get(key, '') for key in history_fields[1:9]},
                   'val_psnr': val_metrics['psnr'] if val_metrics else '',
                   'val_ssim': val_metrics['ssim'] if val_metrics else ''}
            with open(history_path, 'a', newline='') as f:
                csv.DictWriter(f, fieldnames=history_fields).writerow(row)

        barrier()

    # -- Final save --------------------------------------------------------
    if is_main:
        ckpt = {
            'epoch':     total_epochs,
            'model':     raw_model.state_dict(),
            'best_psnr': best_psnr,
            'config':    cfg,
        }
        save_checkpoint(ckpt, os.path.join(output_dir, 'latest.pth'))
        print(f"\nTraining complete. Best PSNR={best_psnr:.2f}  checkpoints -> {output_dir}")

        if not args.no_visualize:
            # Free training state before launching the evaluation subprocess.
            del optimizer, scheduler, criterion, model, raw_model, ema
            gc.collect()
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
            command = [sys.executable, os.path.join(os.path.dirname(__file__), 'scripts',
                                                    'visualize_training.py'),
                       '--config', args.config, '--checkpoint-dir', output_dir]
            if args.smoke_test:
                command.append('--smoke-test')
            if args.no_validate:
                command.append('--curves-only')
            print('Generating training visualizations...', flush=True)
            try:
                subprocess.run(command, check=True)
            except (subprocess.CalledProcessError, OSError) as exc:
                print(f"Warning: training succeeded but visualization failed: {exc}")

    if world_size > 1:
        import torch.distributed as dist_lib
        dist_lib.destroy_process_group()


if __name__ == '__main__':
    main()

