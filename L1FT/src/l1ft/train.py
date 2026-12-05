"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Fine-tune a WAM with endpoint L1 and its original world-model loss.
"""

import argparse
import json
import math
import os
from fractions import Fraction
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, DistributedSampler

from .cli import add_model_arguments
from .config import Settings
from .models.build import build_training_model


class TrainingModel(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native
        native.eval().requires_grad_(False)
        native.mot.float().train().requires_grad_(True)
        native.proprio_encoder.float().train().requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Distributed wrappers may call train(); frozen encoders must stay in eval mode.
        native = self.native
        native.eval()
        native.mot.train(mode)
        native.proprio_encoder.train(mode)
        text = getattr(native.text_encoder, "model", native.text_encoder)
        if isinstance(text, nn.Module):
            text.eval().requires_grad_(False)
        return self

    def forward(self, sample):
        native = self.native
        if native.release_settings.model != "imagewam" and "context" not in sample:
            with torch.no_grad():
                context, mask = native.encode_prompt(sample["instruction"])
            sample = dict(sample, context=context, context_mask=mask)
        # Checkpoint the differentiable objective without changing backbone math.
        return checkpoint(lambda batch: native.training_loss(batch)[0], sample, use_reentrant=False)


def parameter_groups(model, weight_decay):
    return [
        {
            "params": [parameter for parameter in model.parameters() if parameter.requires_grad],
            "weight_decay": weight_decay,
        }
    ]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Fine-tune a WAM with endpoint L1 and its original world-model loss."
    )
    add_model_arguments(parser)
    parser.add_argument(
        "--init",
        type=Path,
        required=True,
        help="Original WAM .pt weights or L1FT model.pt with fixed_noise.pt; optimizer state is reset.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Parent of the converted LeRobot dataset directories.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--checkpoint-interval", type=float, default=0.1, metavar="EPOCHS")
    parser.add_argument("--global-batch", type=int)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sim-root",
        type=Path,
        help="Benchmark simulator for checkpoint evaluation; defaults to LIBERO_ROOT/ROBOTWIN_ROOT.",
    )
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Explicitly save checkpoints without benchmark evaluation.",
    )
    parser.add_argument("--eval-limit", type=int, help="Evaluate only N cases for a smoke run.")
    parser.add_argument("--eval-timeout", type=float, default=float("inf"), metavar="SECONDS")
    args = parser.parse_args(argv)
    global_batch = (
        args.global_batch
        if args.global_batch is not None
        else (128 if args.benchmark == "libero" else 1024)
    )
    world = int(os.environ.get("WORLD_SIZE", 1))
    if (
        args.microbatch < 1
        or world < 1
        or global_batch < 1
        or not math.isfinite(args.epochs)
        or args.epochs <= 0
        or global_batch % (args.microbatch * world)
    ):
        parser.error(
            "Global batch must be divisible by microbatch * world size; epochs and microbatch must be positive."
        )
    if not math.isfinite(args.checkpoint_interval) or args.checkpoint_interval <= 0:
        parser.error("--checkpoint-interval must be positive and finite.")
    if args.eval_limit is not None and args.eval_limit < 1:
        parser.error("--eval-limit must be positive.")
    if not args.eval_timeout > 0:
        parser.error("--eval-timeout must be positive.")
    if not args.skip_evaluation:
        variable = "LIBERO_ROOT" if args.benchmark == "libero" else "ROBOTWIN_ROOT"
        root = args.sim_root or os.environ.get(variable)
        if root is None or not Path(root).is_dir():
            parser.error(
                f"Checkpoint evaluation needs --sim-root or {variable}; use --skip-evaluation to explicitly disable it."
            )
        args.sim_root = Path(root).resolve()
    return args, global_batch, global_batch // (args.microbatch * world)


def checkpoint_steps(updates_per_epoch, epochs, interval):
    """Round epoch boundaries up to full optimizer updates without floating-point drift."""
    if (
        isinstance(updates_per_epoch, bool)
        or not isinstance(updates_per_epoch, int)
        or updates_per_epoch < 1
    ):
        raise ValueError("updates_per_epoch must be a positive integer.")
    try:
        epochs, interval = Fraction(str(epochs)), Fraction(str(interval))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("Epochs and checkpoint interval must be positive and finite.") from error
    if epochs <= 0 or interval <= 0:
        raise ValueError("Epochs and checkpoint interval must be positive and finite.")
    final = math.ceil(updates_per_epoch * epochs)
    spacing = updates_per_epoch * interval
    if spacing <= 1:
        return tuple(range(1, final + 1))
    periodic = {math.ceil(spacing * index) for index in range(1, int(epochs // interval) + 1)}
    return tuple(sorted(periodic | {final}))


def train_steps(
    model, optimizer, loader, sampler, accelerator, accumulation, target_updates, on_update=None
):
    """Keep full global batches and stop at the requested optimizer update."""
    updates_per_epoch = len(loader) // accumulation
    step = epoch = 0
    while step < target_updates:
        sampler.set_epoch(epoch)
        for batch_index, sample in enumerate(loader):
            if batch_index >= updates_per_epoch * accumulation:
                break
            sample = {
                key: value.to(accelerator.device, non_blocking=True)
                if torch.is_tensor(value)
                else value
                for key, value in sample.items()
            }
            with accelerator.accumulate(model):
                loss = model(sample)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss.")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            if accelerator.sync_gradients:
                step += 1
                if on_update is not None:
                    on_update(step)
                if step == 1 or step % 10 == 0:
                    value = accelerator.reduce(loss.detach(), reduction="mean").item()
                    accelerator.print(f"step={step}/{target_updates} loss={value:.5f}")
                if step >= target_updates:
                    break
        epoch += 1


def main(argv=None):
    args, global_batch, accumulation = parse_args(argv)
    settings = Settings(args.model, args.benchmark)
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=accumulation)
    if accelerator.device.type != "cuda":
        raise RuntimeError("Full WAM fine-tuning requires CUDA GPUs.")
    plugin = accelerator.state.deepspeed_plugin
    if str(accelerator.distributed_type).endswith("FSDP") or (
        plugin is not None
        and plugin.deepspeed_config.get("zero_optimization", {}).get("stage") == 3
    ):
        raise ValueError(
            "Training checkpoint export/evaluation supports DDP and DeepSpeed ZeRO-1/2."
        )
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(
        (args.output / name).exists()
        for name in (
            "model.pt",
            "fixed_noise.pt",
            "checkpoints",
            "evaluations",
            "checkpoints.jsonl",
        )
    ):
        raise FileExistsError("Choose a new output directory; training artifacts already exist.")
    set_seed(args.seed)
    native = build_training_model(
        settings,
        args.init,
        device=str(accelerator.device),
        assets=args.assets,
        seed=args.seed,
    )
    model = TrainingModel(native)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, 0.01), lr=args.lr, betas=(0.9, 0.95), eps=1e-8
    )
    from .data import TrainingDataset

    dataset = TrainingDataset(settings, args.data, args.output)
    # Full local batches keep the distributed accumulation contract explicit.
    sampler = DistributedSampler(
        dataset,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        seed=args.seed,
        drop_last=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.microbatch,
        sampler=sampler,
        num_workers=args.workers,
        drop_last=True,
        pin_memory=True,
    )
    if plugin is not None:
        plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = args.microbatch
        plugin.deepspeed_config["train_batch_size"] = global_batch
        plugin.deepspeed_config["gradient_accumulation_steps"] = accumulation
    # Keep the original fixed noise for export; DeepSpeed casts runtime buffers to BF16.
    action_noise = (
        native.lqft_input.q0.detach().cpu().clone() if settings.model == "imagewam" else None
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    if len(loader) < accumulation:
        raise ValueError("The dataset is too small for one global batch.")
    updates_per_epoch = len(loader) // accumulation
    scheduled_steps = checkpoint_steps(updates_per_epoch, args.epochs, args.checkpoint_interval)
    target_updates = scheduled_steps[-1]
    if accelerator.is_main_process:
        config = {
            k: str(v)
            if isinstance(v, Path)
            else (None if isinstance(v, float) and math.isinf(v) else v)
            for k, v in vars(args).items()
        }
        config.update(
            global_batch=global_batch,
            accumulation=accumulation,
            target_updates=target_updates,
            checkpoint_steps=list(scheduled_steps),
            updates_per_epoch=updates_per_epoch,
            optimizer="AdamW",
            mixed_precision="bf16",
            action_loss_weight=1.0,
            world_loss_weight=0.5 if settings.model == "imagewam" else 1.0,
            final_partial_global_batch="dropped",
        )
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    from .training_checkpoints import PeriodicCheckpoints

    checkpoints = PeriodicCheckpoints(
        accelerator,
        model,
        settings,
        args,
        scheduled_steps,
        updates_per_epoch,
        action_noise=action_noise,
    )
    train_steps(
        model,
        optimizer,
        loader,
        sampler,
        accelerator,
        accumulation,
        target_updates,
        on_update=checkpoints,
    )
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
