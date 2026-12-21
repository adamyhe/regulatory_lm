import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from ..dataloader.data_generator_peaks import (
    BedDatasetWithRepeatMasking,
    NarrowpeakDatasetWithRepeatMasking,
)
from .losses import FourierAttributionLoss
from .model import (
    BicausalNet,
    DilatedConvNet,
    DummyBicausalNet,
    InputEmbedder,
    MODULES,
    RegulatoryLM,
    SimpleLMDecoder,
)
from .utils import (
    clean_state_dict,
    cleanup_distributed,
    configure_matmul_precision,
    create_grad_scaler,
    find_latest_checkpoint,
    init_wandb,
    is_main_process,
    resolve_amp_settings,
    save_model,
    seed_worker,
    set_seed,
    setup_distributed,
    unwrap_model,
)

OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
FLOAT_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def run_epoch(
    model,
    dloader,
    device,
    mask_prob,
    num_real_tokens,
    repeat_weight,
    fourier_loss_weight,
    motif_low,
    motif_high,
    smoothing_factor,
    seq_len,
    amp_enabled=False,
    amp_dtype=torch.float32,
    scaler=None,
    optimizer=None,
    is_distributed=False,
    is_main=True,
    wandb_run=None,
    log_every_n_steps=50,
    global_step=0,
    world_size=1,
):
    """
    Runs an epoch of training or validation.
    - mask_prob is the proportion of tokens used to predict (80% masked, 10% mutated, 10% unchanged)
    - Index `num_real_tokens` (4) corresponds to special characters (e.g. "N") and is ignored in CE loss
    - Uses torch.amp.autocast when amp_enabled=True so model master weights & optimizer stay in float32
    """
    lm_loss_fn = torch.nn.CrossEntropyLoss(ignore_index=num_real_tokens, reduction="none")
    fourier_loss_fn = (
        FourierAttributionLoss(
            seq_len, motif_low, motif_high, smoothing_factor, device, num_real_tokens
        )
        if fourier_loss_weight != 0
        else None
    )

    stats = torch.zeros(4, dtype=torch.float64, device=device)
    true_mask_prob, corrupt_relative_prob = 0.8, 2 / 3
    repeat_weight_f = float(repeat_weight)

    step_start_time = time.perf_counter()
    step_seqs = 0

    iterator = tqdm(dloader, ncols=100, unit="batch", disable=not is_main)
    for seqs, is_repeat in iterator:
        seqs_raw = seqs.to(device, dtype=torch.long, non_blocking=True)
        is_repeat = is_repeat.to(device, dtype=torch.long, non_blocking=True)

        to_predict = torch.rand(seqs_raw.shape, device=device) < mask_prob
        potential_mask_locs = torch.rand(seqs_raw.shape, device=device) < true_mask_prob
        potential_corrupt_locs = (
            torch.rand(seqs_raw.shape, device=device) < corrupt_relative_prob
        )
        to_mask = to_predict & potential_mask_locs
        to_corrupt = to_predict & (~potential_mask_locs) & potential_corrupt_locs

        random_corruptions = torch.randint(
            0, num_real_tokens, seqs_raw.shape, device=device
        )

        seqs_input = torch.where(~to_mask, seqs_raw, num_real_tokens + 1)
        seqs_input = torch.where(to_corrupt, random_corruptions, seqs_input)
        seqs_labels = torch.where(to_predict, seqs_raw, num_real_tokens)

        if model.training:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
        else:
            assert optimizer is None

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            logits = model(seqs_input, None)
            lm_loss_unreduced = lm_loss_fn(logits.permute(0, 2, 1), seqs_labels)
            repeat_weight_mask = torch.where(is_repeat == 1, repeat_weight_f, 1.0)
            lm_loss = torch.mean(repeat_weight_mask * lm_loss_unreduced)
            if fourier_loss_fn is not None:
                fourier_loss = fourier_loss_fn(logits, seqs_raw)
                total_loss = lm_loss + fourier_loss_weight * fourier_loss
            else:
                fourier_loss = None
                total_loss = lm_loss

        if model.training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()
            global_step += 1

        bs = seqs_raw.size(0)
        stats[0] += total_loss.detach().to(torch.float64) * bs
        if fourier_loss is not None:
            stats[1] += fourier_loss.detach().to(torch.float64) * bs
        stats[2] += lm_loss.detach().to(torch.float64) * bs
        stats[3] += bs
        step_seqs += bs * world_size

        if (
            model.training
            and wandb_run is not None
            and is_main
            and log_every_n_steps > 0
            and (global_step % log_every_n_steps == 0)
        ):
            elapsed = max(time.perf_counter() - step_start_time, 1e-6)
            log_dict = {
                "train/step_loss": total_loss.item(),
                "train/step_lm_loss": lm_loss.item(),
                "train/step_fourier_loss": (
                    fourier_loss.item() if fourier_loss is not None else 0.0
                ),
                "train/lr": optimizer.param_groups[0]["lr"],
                "train/throughput_seqs_per_sec": step_seqs / elapsed,
                "global_step": global_step,
            }
            if scaler is not None and scaler.is_enabled():
                log_dict["train/grad_scale"] = scaler.get_scale()
            wandb_run.log(log_dict, step=global_step)
            step_start_time = time.perf_counter()
            step_seqs = 0

    if is_distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    denom = max(stats[3].item(), 1.0)
    epoch_total_loss = stats[0].item() / denom
    epoch_fourier_loss = stats[1].item() / denom
    epoch_lm_loss = stats[2].item() / denom
    return epoch_total_loss, epoch_fourier_loss, epoch_lm_loss, global_step


def train_model(
    model,
    train_loader,
    valid_loader,
    num_epochs,
    output_dir,
    early_stopping,
    patience,
    float_dtype,
    mask_prob,
    num_real_tokens,
    repeat_weight,
    fourier_loss_weight,
    motif_low,
    motif_high,
    smoothing_factor,
    seq_len,
    optimizer_cls,
    optimizer_params,
    device,
    is_distributed=False,
    rank=0,
    local_rank=0,
    world_size=1,
    train_sampler=None,
    compile_model=True,
    use_amp=True,
    save_every_n_epochs=1,
    resume_ckpt=None,
    wandb_run=None,
    log_every_n_steps=50,
):
    """Performs model training with proper AMP autocasting, DDP, and optional W&B logging."""
    is_main = is_main_process(rank)
    param_count = sum(p.numel() for p in model.parameters())
    amp_enabled, amp_dtype, use_scaler, model_dtype = resolve_amp_settings(
        float_dtype, device, use_amp=use_amp
    )

    if is_main:
        print(f"Parameter count: {param_count}")
        print(
            f"Device: {device} | DDP: {is_distributed} (world_size={world_size}) | "
            f"AMP: {amp_enabled} (compute={amp_dtype}, weights={model_dtype}, "
            f"scaler={use_scaler}, matmul={torch.get_float32_matmul_precision()})"
        )

    # Keep model weights in float32 for bfloat16/float16 AMP so AdamW master weights
    # and optimizer moments do not suffer bf16/fp16 update underflow.
    model = model.to(device=device, dtype=model_dtype)

    if is_distributed:
        ddp_kwargs = (
            {"device_ids": [local_rank], "output_device": local_rank}
            if device.type == "cuda"
            else {}
        )
        model = DDP(model, **ddp_kwargs)

    if compile_model and device.type == "cuda":
        if is_main:
            print("Model will be compiled")
        model = torch.compile(model)

    optimizer = optimizer_cls(model.parameters(), **optimizer_params)
    scaler = create_grad_scaler(use_scaler, device_type=device.type)

    start_epoch = 0
    counter = 0
    best_valid_epoch_loss = float("inf")
    global_step = 0

    if resume_ckpt is not None:
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(clean_state_dict(ckpt["model_state"]))
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_valid_epoch_loss = float(
            ckpt.get("best_valid_epoch_loss", ckpt.get("validation_loss", float("inf")))
        )
        counter = int(ckpt.get("early_stopping_counter", 0))
        if is_main:
            print(
                f"Resumed from {resume_ckpt}: start_epoch={start_epoch}, "
                f"global_step={global_step}, best_valid_loss={best_valid_epoch_loss:.6f}"
            )
        if start_epoch >= num_epochs:
            if is_main:
                print(f"Training already completed ({start_epoch}/{num_epochs} epochs).")
            return

    log_file = None
    if is_main:
        log_path = os.path.join(output_dir, "train_log.tsv")
        file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
        log_file = open(log_path, "a" if (resume_ckpt is not None and file_exists) else "w")
        if not (resume_ckpt is not None and file_exists):
            log_file.write(
                "epoch\ttrain_loss\ttrain_fourier_loss\ttrain_lm_loss\t"
                "valid_loss\tvalid_fourier_loss\tvalid_lm_loss\n"
            )

    try:
        for epoch in range(start_epoch, num_epochs):
            epoch_start = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            (
                train_epoch_loss,
                train_epoch_fourier_loss,
                train_epoch_lm_loss,
                global_step,
            ) = run_epoch(
                model,
                train_loader,
                device,
                mask_prob,
                num_real_tokens,
                repeat_weight,
                fourier_loss_weight,
                motif_low,
                motif_high,
                smoothing_factor,
                seq_len,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                scaler=scaler,
                optimizer=optimizer,
                is_distributed=is_distributed,
                is_main=is_main,
                wandb_run=wandb_run,
                log_every_n_steps=log_every_n_steps,
                global_step=global_step,
                world_size=world_size,
            )

            with torch.no_grad():
                model.eval()
                (
                    valid_epoch_loss,
                    valid_epoch_fourier_loss,
                    valid_epoch_lm_loss,
                    _,
                ) = run_epoch(
                    model,
                    valid_loader,
                    device,
                    mask_prob,
                    num_real_tokens,
                    repeat_weight,
                    fourier_loss_weight,
                    motif_low,
                    motif_high,
                    smoothing_factor,
                    seq_len,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    scaler=None,
                    optimizer=None,
                    is_distributed=is_distributed,
                    is_main=is_main,
                    wandb_run=None,
                    log_every_n_steps=0,
                    global_step=global_step,
                    world_size=world_size,
                )

            epoch_time = time.perf_counter() - epoch_start
            improved = valid_epoch_loss < best_valid_epoch_loss
            if improved:
                best_valid_epoch_loss = valid_epoch_loss
                counter = 0
            elif early_stopping:
                counter += 1

            if is_main:
                print(
                    f"Epoch {epoch}: train_loss = {train_epoch_loss}, "
                    f"train_fourier_loss = {train_epoch_fourier_loss}, "
                    f"train_lm_loss = {train_epoch_lm_loss}, "
                    f"valid_loss = {valid_epoch_loss}, "
                    f"valid_fourier_loss = {valid_epoch_fourier_loss}, "
                    f"valid_lm_loss = {valid_epoch_lm_loss} "
                    f"({epoch_time:.1f}s)"
                )
                log_file.write(
                    f"{epoch}\t{train_epoch_loss}\t{train_epoch_fourier_loss}\t"
                    f"{train_epoch_lm_loss}\t{valid_epoch_loss}\t"
                    f"{valid_epoch_fourier_loss}\t{valid_epoch_lm_loss}\n"
                )
                log_file.flush()
                extra_ckpt_state = {
                    "global_step": global_step,
                    "best_valid_epoch_loss": best_valid_epoch_loss,
                    "early_stopping_counter": counter,
                    "wandb_run_id": wandb_run.id if wandb_run is not None else None,
                }
                if scaler.is_enabled():
                    extra_ckpt_state["scaler_state"] = scaler.state_dict()

                save_model(
                    model,
                    optimizer,
                    valid_epoch_loss,
                    epoch,
                    os.path.join(output_dir, "last.pt"),
                    extra_state=extra_ckpt_state,
                )
                if save_every_n_epochs > 0 and (
                    (epoch + 1) % save_every_n_epochs == 0 or epoch == num_epochs - 1
                ):
                    save_model(
                        model,
                        optimizer,
                        valid_epoch_loss,
                        epoch,
                        os.path.join(output_dir, f"checkpoint_{epoch}.pt"),
                        extra_state=extra_ckpt_state,
                    )
                if improved:
                    save_model(
                        model,
                        optimizer,
                        valid_epoch_loss,
                        epoch,
                        os.path.join(output_dir, "best.pt"),
                        extra_state=extra_ckpt_state,
                    )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "epoch": epoch,
                            "train/loss": train_epoch_loss,
                            "train/fourier_loss": train_epoch_fourier_loss,
                            "train/lm_loss": train_epoch_lm_loss,
                            "valid/loss": valid_epoch_loss,
                            "valid/fourier_loss": valid_epoch_fourier_loss,
                            "valid/lm_loss": valid_epoch_lm_loss,
                            "valid/best_loss": best_valid_epoch_loss,
                            "epoch_time_sec": epoch_time,
                            "global_step": global_step,
                        },
                        step=global_step,
                    )

            if early_stopping and counter == patience:
                if is_main:
                    print("Stopped early")
                break
    finally:
        if log_file is not None:
            log_file.close()


def _build_datasets(args, is_main):
    dataset_cls = (
        NarrowpeakDatasetWithRepeatMasking
        if args["data_format"] == "narrowpeak"
        else BedDatasetWithRepeatMasking
    )
    common_kwargs = {
        "peak_file": args["peak_file"],
        "genome_fa": args["genome"],
        "jitter": args["max_jitter"],
        "min_stretch": args["min_stretch"],
        "seq_len": args["seq_len"],
        "n_jobs": args.get("n_jobs", 4),
        "cache_dir": args.get("packed_cache_dir", None),
        "mmap_cache": args.get("mmap_cache", True),
        "verbose": is_main,
    }
    train_dataset = dataset_cls(
        chrom_list=args["train_chrom_list"], mode="train", **common_kwargs
    )
    valid_dataset = dataset_cls(
        chrom_list=args["valid_chrom_list"], mode="valid", **common_kwargs
    )
    return train_dataset, valid_dataset


def main():
    args_path = sys.argv[1]
    with open(args_path, "r") as f:
        args = yaml.safe_load(f)

    is_distributed, rank, local_rank, world_size, device = setup_distributed()
    is_main = is_main_process(rank)
    wandb_run = None

    try:
        # Synchronize initial seed across ranks so model weights initialize identically
        set_seed(args["seed"])

        output_dir = args["output_dir"]
        resume_enabled = bool(args.get("resume", False))
        if resume_enabled:
            run_dir = output_dir
        else:
            run_dir = (
                os.path.join(output_dir, f"run_{time.strftime('%Y%m%d_%H%M%S')}")
                if is_main
                else ""
            )
            if is_distributed:
                run_dir_list = [run_dir]
                dist.broadcast_object_list(run_dir_list, src=0)
                run_dir = run_dir_list[0]

        resume_ckpt = None
        resume_wandb_id = None
        if resume_enabled:
            if is_main:
                resume_ckpt = find_latest_checkpoint(run_dir)
                if resume_ckpt is not None:
                    ckpt_meta = torch.load(
                        resume_ckpt, map_location="cpu", weights_only=False
                    )
                    resume_wandb_id = ckpt_meta.get("wandb_run_id", None)
                    del ckpt_meta
            if is_distributed:
                ckpt_list = [resume_ckpt]
                dist.broadcast_object_list(ckpt_list, src=0)
                resume_ckpt = ckpt_list[0]

        if is_main:
            print(f"Saving to {run_dir}")
            os.makedirs(run_dir, exist_ok=True)
            args_out_path = os.path.join(run_dir, "args.json")
            with open(args_out_path, "w") as f:
                json.dump(args, f, indent=4)

        if args["data_format"] not in ("narrowpeak", "bed"):
            raise ValueError(f"Unsupported data_format: {args['data_format']}")

        # When using a shared packed_cache_dir under DDP, let rank 0 build the cache once
        # and let all other ranks memory-map it immediately after the barrier.
        if is_distributed and args.get("packed_cache_dir") is not None:
            if is_main:
                train_dataset, valid_dataset = _build_datasets(args, is_main=True)
            dist.barrier()
            if not is_main:
                train_dataset, valid_dataset = _build_datasets(args, is_main=False)
        else:
            train_dataset, valid_dataset = _build_datasets(args, is_main=is_main)

        num_workers = int(args.get("num_workers", 4))
        train_sampler = (
            DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=args.get("shuffle", True),
                seed=args["seed"],
                drop_last=True,
            )
            if is_distributed
            else None
        )
        valid_sampler = (
            DistributedSampler(
                valid_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )
            if is_distributed
            else None
        )

        loader_generator = torch.Generator()
        loader_generator.manual_seed(args["seed"] + rank)

        train_loader = DataLoader(
            train_dataset,
            batch_size=args["batch_size"],
            shuffle=(args.get("shuffle", True) if train_sampler is None else False),
            sampler=train_sampler,
            pin_memory=(device.type == "cuda"),
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            worker_init_fn=seed_worker,
            generator=loader_generator,
            drop_last=True,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=args["batch_size"],
            shuffle=False,
            sampler=valid_sampler,
            pin_memory=(device.type == "cuda"),
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            worker_init_fn=seed_worker,
        )

        embedder_kwargs = args.get("embedder_kwargs", {})
        encoder_kwargs = args.get("encoder_kwargs", {})
        decoder_kwargs = args.get("decoder_kwargs", {})
        model_kwargs = args.get("model_kwargs", {})

        embedder = MODULES[args["embedder"]](
            args["embedding_size"],
            vocab_size=args["num_real_tokens"] + 2,
            masking=True,
            **embedder_kwargs,
        )
        encoder = MODULES[args["encoder"]](
            args["embedding_size"], args["num_encoder_layers"], **encoder_kwargs
        )
        decoder = MODULES[args["decoder"]](args["embedding_size"], **decoder_kwargs)
        model = RegulatoryLM(embedder, encoder, decoder, **model_kwargs)

        # Diversify per-rank RNG after identical model weight initialization
        if is_distributed:
            set_seed(args["seed"] + rank)

        optimizer_cls = OPTIMIZERS[args["optimizer"]]
        float_dtype = FLOAT_DTYPES[args["float_dtype"]]
        use_amp = bool(args.get("use_amp", True))
        matmul_precision = configure_matmul_precision(
            args.get("matmul_precision", "highest")
        )
        amp_enabled, amp_dtype, use_scaler, model_dtype = resolve_amp_settings(
            float_dtype, device, use_amp=use_amp
        )

        wandb_cfg = args.get("wandb") or {}
        log_every_n_steps = int(wandb_cfg.get("log_every_n_steps", 50))
        wandb_run = init_wandb(
            args,
            run_dir,
            is_main=is_main,
            resume_run_id=resume_wandb_id,
            extra_config={
                "world_size": world_size,
                "effective_batch_size": args["batch_size"] * world_size,
                "amp_enabled": amp_enabled,
                "amp_dtype": str(amp_dtype),
                "model_weight_dtype": str(model_dtype),
                "use_grad_scaler": use_scaler,
                "matmul_precision": matmul_precision,
                "param_count": sum(p.numel() for p in model.parameters()),
                "run_dir": run_dir,
                "script": "train_peaks_with_repeat_suppression_and_fourier_loss",
            },
        )

        train_model(
            model,
            train_loader,
            valid_loader,
            args["num_epochs"],
            run_dir,
            args["early_stopping"],
            args["patience"],
            float_dtype,
            args["mask_prob"],
            args["num_real_tokens"],
            args["repeat_weight"],
            args["fourier_loss_weight"],
            args["motif_low"],
            args["motif_high"],
            args["smoothing_factor"],
            args["seq_len"],
            optimizer_cls,
            args["optimizer_params"],
            device=device,
            is_distributed=is_distributed,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            train_sampler=train_sampler,
            compile_model=args.get("compile", True),
            use_amp=use_amp,
            save_every_n_epochs=int(args.get("save_every_n_epochs", 1)),
            resume_ckpt=resume_ckpt,
            wandb_run=wandb_run,
            log_every_n_steps=log_every_n_steps,
        )
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed(is_distributed)


if __name__ == "__main__":
    main()
