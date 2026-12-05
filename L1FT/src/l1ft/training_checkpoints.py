"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Save and evaluate scheduled checkpoints across replicated training ranks.
"""

import json
import os
import traceback
from pathlib import Path

import torch
from accelerate.utils import broadcast_object_list

from .models.build import export_weights


def run_on_main(accelerator, action):
    """Relay evaluation progress and failures so every training rank stays synchronized."""
    distributed = accelerator.num_processes > 1

    def progress():
        if distributed:
            broadcast_object_list([False, None], from_process=0)

    if accelerator.is_main_process:
        error = None
        try:
            action(progress)
        except Exception:
            error = traceback.format_exc()
        status = [True, error]
        if distributed:
            broadcast_object_list(status, from_process=0)
    else:
        while True:
            status = [False, None]
            broadcast_object_list(status, from_process=0)
            if status[0]:
                break
    if status[1] is not None:
        raise RuntimeError("Checkpoint save/evaluation failed:\n" + status[1])


class PeriodicCheckpoints:
    def __init__(
        self, accelerator, model, settings, args, steps, updates_per_epoch, *, action_noise=None
    ):
        self.accelerator = accelerator
        self.model = model
        self.settings = settings
        self.args = args
        self.steps = frozenset(steps)
        self.final_step = max(steps)
        self.updates_per_epoch = updates_per_epoch
        self.action_noise = action_noise

    def __call__(self, step):
        if step not in self.steps:
            return
        self.accelerator.wait_for_everyone()
        run_on_main(self.accelerator, lambda progress: self.save(step, progress))

    def save(self, step, progress):
        args = self.args
        output = Path(args.output)
        directory = output / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        name = f"step_{step:07d}"
        destination = directory / name
        if destination.exists():
            raise FileExistsError(f"Checkpoint already exists: {destination}")
        native = self.accelerator.unwrap_model(self.model).native
        weights, noise_sidecar = export_weights(native)
        if self.action_noise is not None:
            noise_sidecar["action"] = self.action_noise.clone()
        temporary = directory / (name + ".tmp")
        temporary.mkdir()
        # Publish the directory only after both files have been written successfully.
        for filename, state in (("model.pt", weights), ("fixed_noise.pt", noise_sidecar)):
            with (temporary / filename).open("xb") as stream:
                torch.save(state, stream)
        temporary.rename(destination)
        checkpoint = destination / "model.pt"
        if step == self.final_step:
            # Publish model.pt last so its required sidecar is already available.
            os.link(destination / "fixed_noise.pt", output / "fixed_noise.pt")
            os.link(checkpoint, output / "model.pt")
        progress()
        epoch = step / self.updates_per_epoch
        record = {"step": step, "epoch": epoch, "checkpoint": str(checkpoint)}
        try:
            if args.skip_evaluation:
                record["evaluation"] = "skipped"
            else:
                from .training_evaluation import evaluate_training_checkpoint

                evaluation = output / "evaluations" / name
                summary = evaluate_training_checkpoint(
                    native,
                    self.settings,
                    args.sim_root,
                    evaluation,
                    checkpoint=checkpoint,
                    epoch=epoch,
                    step=step,
                    weights=weights,
                    noise_sidecar=noise_sidecar,
                    limit=args.eval_limit,
                    timeout=args.eval_timeout,
                    on_case=progress,
                )
                record["evaluation"] = str(evaluation / "summary.json")
                record["success_rate_percent"] = summary["mean_success_rate_percent"]
        except Exception:
            record["evaluation_error"] = traceback.format_exc()
            raise
        finally:
            with (output / "checkpoints.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        self.accelerator.print(f"Saved {checkpoint} (epoch={epoch:.6f})")
