import glob
import math
import os
import random
import re

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR


def unwrap_model(model):
    """Unwrap DDP, DataParallel, and torch.compile wrappers in any nesting order."""
    while True:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif hasattr(model, "module"):
            model = model.module
        else:
            return model


def clean_state_dict(state_dict):
    """Strip leading 'module.' and '_orig_mod.' prefixes from checkpoint keys."""
    cleaned = {}
    for k, v in state_dict.items():
        new_k = k
        while new_k.startswith("module.") or new_k.startswith("_orig_mod."):
            if new_k.startswith("module."):
                new_k = new_k[len("module.") :]
            elif new_k.startswith("_orig_mod."):
                new_k = new_k[len("_orig_mod.") :]
        cleaned[new_k] = v
    return cleaned


def save_model(
    model,
    optimizer,
    validation_loss,
    epoch,
    save_path,
    scheduler=None,
    extra_state=None,
):
    raw_model = unwrap_model(model)
    save_dict = {
        "model_state": raw_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "validation_loss": validation_loss,
    }
    if scheduler is not None:
        save_dict["scheduler_state"] = scheduler.state_dict()
    if extra_state:
        save_dict.update(extra_state)

    # Atomic write so preemption mid-save never corrupts an existing checkpoint
    tmp_path = f"{save_path}.{os.getpid()}.tmp"
    torch.save(save_dict, tmp_path)
    os.replace(tmp_path, save_path)


def find_latest_checkpoint(run_dir):
    """Return path to last.pt or the highest-epoch checkpoint_*.pt in run_dir, or None."""
    if not run_dir or not os.path.isdir(run_dir):
        return None
    last_path = os.path.join(run_dir, "last.pt")
    if os.path.isfile(last_path):
        return last_path
    best_epoch = -1
    best_path = None
    for path in glob.glob(os.path.join(run_dir, "checkpoint_*.pt")):
        m = re.search(r"checkpoint_(\d+)\.pt$", os.path.basename(path))
        if m:
            ep = int(m.group(1))
            if ep > best_epoch:
                best_epoch = ep
                best_path = path
    return best_path


def load_model(model, optimizer, load_path, map_location=None):
    load_dict = torch.load(load_path, map_location=map_location)
    if model is not None:
        raw_model = unwrap_model(model)
        raw_model.load_state_dict(clean_state_dict(load_dict["model_state"]))
    if optimizer is not None and "optimizer_state" in load_dict:
        optimizer.load_state_dict(load_dict["optimizer_state"])

    return model, optimizer, load_dict["epoch"], load_dict["validation_loss"]


def print_and_log(string, file):
    """
    Handy function to print something to a terminal and write it to a log file
    """
    print(string)
    file.write(string.replace(": ", ",").replace(" = ", ",") + "\n")


def create_lr_scheduler(optimizer, total_steps, warmup_steps, peak_lr, min_lr):
    print(total_steps, warmup_steps, min_lr)
    warmup = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=min_lr)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
    return scheduler


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    """Seed NumPy and Python RNGs for DataLoader workers deterministically per worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def setup_distributed():
    """Initialize torch.distributed when launched via torchrun / distributed env vars.

    Returns (is_distributed, rank, local_rank, world_size, device).
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        return True, rank, local_rank, world_size, device

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return False, 0, 0, 1, device


def cleanup_distributed(is_distributed):
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def configure_matmul_precision(matmul_precision="highest"):
    """Configure PyTorch float32 matmul precision ('highest'=IEEE fp32, 'high'=TF32, 'medium'=bf16)."""
    if matmul_precision not in ("highest", "high", "medium"):
        raise ValueError(
            f"Unsupported matmul_precision={matmul_precision!r}; "
            "expected 'highest', 'high' (TF32), or 'medium'."
        )
    torch.set_float32_matmul_precision(matmul_precision)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = matmul_precision != "highest"
    return matmul_precision


def resolve_amp_settings(float_dtype, device, use_amp=True):
    """Resolve AMP autocasting vs pure-dtype settings.

    When use_amp=True (default) and float_dtype is bfloat16 or float16, model
    master weights and optimizer states stay in float32 and torch.amp.autocast
    handles mixed precision during forward/loss (with GradScaler for float16).
    When use_amp=False, the model weights are cast directly to float_dtype
    (useful only for reproducing legacy pure-bf16 behavior).
    """
    if float_dtype in (torch.bfloat16, torch.float16):
        if not use_amp:
            return False, float_dtype, False, float_dtype
        if device.type == "cuda":
            return True, float_dtype, (float_dtype == torch.float16), torch.float32
        if float_dtype == torch.bfloat16:
            return True, torch.bfloat16, False, torch.float32
        return False, torch.float32, False, torch.float32
    return False, float_dtype, False, float_dtype


def create_grad_scaler(use_scaler, device_type="cuda"):
    """Create a GradScaler compatible with both PyTorch 2.2 and newer versions."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device_type, enabled=use_scaler)
    return torch.cuda.amp.GradScaler(enabled=use_scaler)


def init_wandb(args, run_dir, is_main, extra_config=None, resume_run_id=None):
    """Initialize Weights & Biases on rank 0 when enabled in config."""
    if not is_main:
        return None

    wandb_cfg = args.get("wandb") or {}
    enabled = bool(wandb_cfg.get("enabled", args.get("use_wandb", False)))
    mode = wandb_cfg.get("mode", "online")
    if not enabled or mode == "disabled":
        return None

    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb logging is enabled in the config, but `wandb` is not installed. "
            "Install it with `pip install wandb`."
        ) from exc

    config = dict(args)
    if extra_config:
        config.update(extra_config)

    init_kwargs = dict(
        project=wandb_cfg.get("project", "regulatory_lm"),
        entity=wandb_cfg.get("entity", None),
        name=wandb_cfg.get("name", os.path.basename(run_dir)),
        group=wandb_cfg.get("group", None),
        tags=wandb_cfg.get("tags", None),
        mode=mode,
        dir=run_dir,
        config=config,
    )
    if resume_run_id:
        init_kwargs["id"] = resume_run_id
        init_kwargs["resume"] = "allow"

    run = wandb.init(**init_kwargs)
    return run
