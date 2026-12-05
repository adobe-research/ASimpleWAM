"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Train the FAR action head with frozen visual features and masked L1 loss.
"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from far.config import BACKBONES, BENCHMARKS, load_config, load_training_config
from far.data import Demonstrations
from far.encoders import FrozenEncoder
from far.model import FAR, masked_l1
from far.policy import autocast, load_head
from far.preprocessing import shift_cameras
from far.training import run_on_primary, save_and_evaluate
from far.utils import write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Train the FAR action head with frozen visual features and masked L1.")
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Fine-tune an existing action head; otherwise train from scratch.")
    parser.add_argument("--epochs", type=int, help="Training epochs (default: 10).")
    parser.add_argument("--batch-size", type=int, default=16, help="Per GPU.")
    parser.add_argument("--global-batch-size", type=int, help="Effective batch (default: LIBERO 256, RoboTwin 1024).")
    parser.add_argument("--accumulate", type=int, help="Override accumulation; otherwise derive it from the global batch.")
    parser.add_argument("--lr", type=float, help="Peak learning rate (default: LIBERO 3e-5, RoboTwin 1e-4).")
    parser.add_argument("--horizon", type=int,
                        help="Action chunk length (default: initialized head's horizon; otherwise LIBERO 16, RoboTwin 32).")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-shift", type=int, default=0, help="LIBERO only; shift each camera independently.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=93001)
    parser.add_argument("--simulator", type=Path, help="Evaluation simulator; defaults to LIBERO_ROOT or ROBOTWIN_ROOT.")
    parser.add_argument("--eval-device", help="Evaluation device (default: rank 0's training device).")
    parser.add_argument("--eval-limit", type=int, help="Evaluate only this many cases per epoch for a smoke run.")
    parser.add_argument("--skip-eval", action="store_true", help="Train without the default per-epoch benchmark evaluation.")
    args = parser.parse_args()
    defaults = load_training_config(args.benchmark)
    args.epochs = defaults["epochs"] if args.epochs is None else args.epochs
    args.lr = defaults["lr"] if args.lr is None else args.lr
    if args.horizon is None:
        args.horizon = (load_config(args.benchmark, args.backbone, checkpoint=args.init)["model"]["horizon"]
                        if args.init is not None else defaults["horizon"])
    world = int(os.environ.get("WORLD_SIZE", 1))
    if (min(args.epochs, args.batch_size, world) < 1
            or (args.accumulate is not None and args.accumulate < 1) or not 0 <= args.ema < 1):
        parser.error("Epochs, batch size and accumulation must be positive; EMA must be in [0, 1).")
    microbatch = args.batch_size * world
    if args.accumulate is None:
        args.global_batch_size = defaults["global_batch_size"] if args.global_batch_size is None else args.global_batch_size
        if args.global_batch_size < microbatch or args.global_batch_size % microbatch:
            parser.error("Global batch size must be a positive multiple of --batch-size times WORLD_SIZE.")
        args.accumulate = args.global_batch_size // microbatch
    else:
        effective_batch = microbatch * args.accumulate
        if args.global_batch_size is not None and args.global_batch_size != effective_batch:
            parser.error("--global-batch-size conflicts with --batch-size, --accumulate and WORLD_SIZE.")
        args.global_batch_size = effective_batch
    if args.image_shift and args.benchmark != "LIBERO":
        parser.error("Camera-shift augmentation is defined only for LIBERO.")
    if args.horizon < 1:
        parser.error("--horizon must be positive.")
    if args.eval_limit is not None and args.eval_limit < 1:
        parser.error("--eval-limit must be positive.")
    variable = "LIBERO_ROOT" if args.benchmark == "LIBERO" else "ROBOTWIN_ROOT"
    simulator = args.simulator or os.environ.get(variable)
    args.simulator = Path(simulator).expanduser().resolve() if simulator else None
    if not args.skip_eval and (args.simulator is None or not args.simulator.is_dir()):
        parser.error(f"Per-epoch evaluation requires --simulator or {variable} pointing to an installed simulator. "
                     "Use --skip-eval only for training without evaluation.")
    args.output = args.output.resolve()
    return args


def learning_rate(step, total_steps, base_lr, warmup_steps):
    """One-based optimizer steps: linear warmup followed by cosine decay."""
    warmup = min(1.0, step / max(1, warmup_steps))
    progress = max(0.0, (step - warmup_steps - 1) / max(1, total_steps - warmup_steps))
    return base_lr * warmup * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def update_ema(ema, model, decay):
    for average, current in zip(ema.parameters(), model.parameters()):
        average.mul_(decay).add_(current, alpha=1 - decay)


def train(args, device, rank, world):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    config = load_config(args.benchmark, args.backbone, checkpoint=args.init)
    config = {**config, "model": {**config["model"], "horizon": args.horizon}}
    if not args.skip_eval and args.horizon < config.get("replan_steps", 1):
        raise ValueError("The action horizon must cover the benchmark's evaluation replanning interval.")

    def prepare_output():
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()):
            raise FileExistsError(f"Use a new or empty training output directory: {args.output}")
        record = {**vars(args), "world_size": world}
        (args.output / "training.json").write_text(json.dumps(record, default=str, indent=2) + "\n")
        write_json(args.output / "training_config.json", config)

    run_on_primary(prepare_output, rank, world, device)
    model = FAR(FrozenEncoder(config), config["model"])
    if args.init:
        load_head(model.head, args.init)
    model.to(device).train()
    model.head.predictor.transformer.gradient_checkpointing = args.gradient_checkpointing
    ema = deepcopy(model.head).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.95))
    dataset = Demonstrations(args.data, config)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    network = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False) if world > 1 else model
    total_updates = math.ceil(len(loader) / args.accumulate) * args.epochs

    step = 0
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros(2, device=device)
        for batch_index, batch in enumerate(loader):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            images = shift_cameras(batch["images"], args.image_shift)
            group_start = (batch_index // args.accumulate) * args.accumulate
            # Weight microbatches by example count, including the final partial group.
            group_examples = min(args.accumulate * args.batch_size,
                                 len(sampler) - group_start * args.batch_size)
            update = (batch_index + 1) % args.accumulate == 0 or batch_index + 1 == len(loader)
            sync = network.no_sync() if world > 1 and not update else nullcontext()
            with sync, autocast(device):
                prediction = network(images, batch["task_id"])
                loss = masked_l1(prediction, batch["actions"], batch["valid"])
                (loss * len(images) / group_examples).backward()
            running[0] += loss.detach() * len(images)
            running[1] += len(images)
            if update:
                step += 1
                lr = learning_rate(step, total_updates, args.lr, args.warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.head.parameters(), args.clip_grad, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema(ema, model.head, args.ema)
        if world > 1:
            dist.all_reduce(running)
        if rank == 0:
            print(json.dumps({"epoch": epoch + 1, "step": step,
                              "loss": float(running[0] / running[1]), "lr": lr}), flush=True)
        run_on_primary(lambda: save_and_evaluate(model.head, ema, config, args, epoch + 1, device),
                       rank, world, device)


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        # Full benchmark evaluation can take hours while other ranks wait.
        dist.init_process_group("nccl", timeout=timedelta(days=7))
    try:
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        train(args, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
