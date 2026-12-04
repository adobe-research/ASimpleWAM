"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Coordinate epoch checkpoints and isolated benchmark evaluation during training.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from torch import distributed as dist

from .config import ROOT
from .utils import write_json


def run_on_primary(action, rank, world, device):
    """Run once and communicate failure before any rank resumes training."""
    result, error = None, None
    if rank == 0:
        try:
            result = action()
        except Exception as exception:
            if world == 1:
                raise
            error = f"{type(exception).__name__}: {exception}"
    if world > 1:
        status = [error]
        dist.broadcast_object_list(status, src=0, device=device)
        if status[0] is not None:
            raise RuntimeError(f"Primary rank failed: {status[0]}")
    return result


def save_and_evaluate(model_head, ema, config, args, epoch, device):
    """Save an immutable epoch, then reuse the standalone benchmark evaluator."""
    output = Path(args.output).resolve()
    directory = output / f"epoch_{epoch:04d}"
    directory.mkdir(parents=True, exist_ok=False)
    checkpoints = {"model.pt": model_head, "ema.pt": ema}
    for name, module in checkpoints.items():
        torch.save(module.state_dict(), directory / name)
    write_json(directory / "training_config.json", config)

    # Replace latest files without following links into an earlier epoch.
    with TemporaryDirectory(prefix=".latest-", dir=output) as temporary:
        for name in checkpoints:
            path = Path(temporary) / name
            shutil.copyfile(directory / name, path)
            path.replace(output / name)
    if args.skip_eval:
        return directory

    command = [sys.executable, str(ROOT / "eval.py"),
               "--benchmark", args.benchmark, "--backbone", args.backbone,
               "--checkpoint", str(directory / "ema.pt"),
               "--simulator", str(Path(args.simulator).resolve()),
               "--output", str(directory / "evaluation"),
               "--device", args.eval_device or str(device)]
    if args.eval_limit is not None:
        command.extend(("--limit", str(args.eval_limit)))
    environment = os.environ.copy()
    distributed_keys = {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                        "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}
    for key in list(environment):
        if key in distributed_keys or key.startswith("TORCHELASTIC_"):
            del environment[key]
    environment.setdefault("MUJOCO_GL", "egl")
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        # Let the evaluator use inactive blocks cached by the training allocator.
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    subprocess.run(command, check=True, cwd=ROOT, env=environment)
    return directory
