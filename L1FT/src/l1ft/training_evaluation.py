"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Evaluate exported checkpoints using the loaded model without changing training state.
"""

from collections import deque
from contextlib import contextmanager
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .config import CASE_DIRS
from .evaluate import _evaluate_cases, summarize
from .evaluation.common import read_cases
from .models.build import assemble_checkpoint
from .policy import Policy
from .preprocessing import Preprocessor


class TrainingPolicy(Policy):
    """Reuse the normal policy preprocessing and prediction with an existing model."""

    def __init__(self, native, settings):
        self.settings = settings
        self.model = native
        self.processor = Preprocessor(settings)
        # Compiled inference caches must not capture the mutable training parameters.
        self.compile_action_infer = False
        self.queue = deque()


@contextmanager
def evaluation_state(native):
    """Restore RNG, exact per-module modes, and backend settings even on failure."""
    modules = dict.fromkeys(native.modules())
    text = getattr(native.text_encoder, "model", native.text_encoder)
    if isinstance(text, nn.Module):
        modules.update(dict.fromkeys(text.modules()))
    modes = {module: module.training for module in modules}
    parameters = {
        parameter: parameter.requires_grad
        for module in modules
        for parameter in module.parameters(recurse=False)
    }
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    precision = torch.get_float32_matmul_precision()
    deterministic = torch.get_deterministic_debug_mode()
    cudnn_flags = {
        key: getattr(torch.backends.cudnn, key)
        for key in ("enabled", "benchmark", "benchmark_limit", "deterministic", "allow_tf32")
    }
    device = torch.device(native.device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    try:
        # Only the native model's CUDA device is touched; no contexts on other ranks' GPUs.
        with torch.random.fork_rng(devices=devices):
            native.eval()
            if isinstance(text, nn.Module):
                text.eval()
            # Exported weights already carry the same dtypes as standalone inference.
            with torch.autocast(device_type=device.type, enabled=False):
                yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        for module, mode in modes.items():
            module.training = mode
        for parameter, requires_grad in parameters.items():
            parameter.requires_grad_(requires_grad)
        torch.set_float32_matmul_precision(precision)
        torch.set_deterministic_debug_mode(deterministic)
        for key, value in cudnn_flags.items():
            setattr(torch.backends.cudnn, key, value)


class _EvaluationCall(nn.Module):
    """Keep parameter rebinding active across the complete benchmark case loop."""

    def __init__(self, native):
        super().__init__()
        self.native = native

    def forward(self, settings, cases, args, stream, on_case):
        policy = TrainingPolicy(self.native, settings)
        return _evaluate_cases(
            policy, settings, cases, args, stream, on_case=on_case, on_progress=on_case
        )


def _checkpoint_bindings(native, weights):
    """Bind each tied tensor once, retaining the checkpoint's exact saved dtype."""
    tensors = dict(native.named_parameters(remove_duplicate=False))
    tensors.update(native.named_buffers(remove_duplicate=False))
    bindings = {}
    groups = [("mot", "mot"), ("proprio_encoder", "proprio_encoder")]
    if hasattr(native, "lqft_input"):
        groups.append(("action_input", "lqft_input"))
    for saved_name, module_name in groups:
        state = getattr(native, module_name).state_dict()
        if set(weights[saved_name]) != set(state):
            raise ValueError(f"Checkpoint {saved_name} keys differ from the training model.")
        for key in state:
            name = f"{module_name}.{key}"
            value = weights[saved_name][key]
            if value.shape != tensors[name].shape:
                raise ValueError(f"Checkpoint tensor shape differs for {name}.")
            # Aliases (video_expert / mot / dit, FLUX block lists) can have separate
            # exported Tensor objects. The last state_dict alias matches load order.
            bindings[id(tensors[name])] = value
    for name in ("fixed_action_noise", "fixed_video_noise"):
        if hasattr(native, name):
            value = weights[name]
            if value.shape != tensors[name].shape:
                raise ValueError(f"Checkpoint tensor shape differs for {name}.")
            bindings[id(tensors[name])] = value
    values = {
        identity: value.detach().to(device=native.device) for identity, value in bindings.items()
    }
    result = {}
    # A shared module may be reachable through video_expert, mot and dit. Rebinding
    # every path would swap the same attribute repeatedly, breaking restoration in
    # PyTorch 2.7. Visit each module once, while retaining distinct tied attributes.
    for module_name, module in native.named_modules():
        members = dict(module.named_parameters(recurse=False, remove_duplicate=False))
        members.update(module.named_buffers(recurse=False, remove_duplicate=False))
        for key, tensor in members.items():
            if id(tensor) in values:
                name = f"{module_name}.{key}" if module_name else key
                result[f"native.{name}"] = values[id(tensor)]
    return result


def evaluate_training_checkpoint(
    native,
    settings,
    simulator,
    output,
    *,
    checkpoint,
    weights,
    noise_sidecar,
    epoch,
    step,
    limit=None,
    timeout=float("inf"),
    on_case=None,
):
    """Evaluate the full benchmark on rank zero using replicated DDP/ZeRO-2 weights.

    The caller synchronizes ranks and propagates failures. ZeRO-3/FSDP parameters
    require collective gathering and are not supported by this single-rank helper.
    Pass the same export_weights pair that was saved to the checkpoint directory. Only
    trainable modules and fixed-noise buffers are rebound; frozen VAE/text encoders
    remain shared. Original Parameter objects, storages and optimizer references
    are restored by functional_call, including when a simulator raises an error.
    """
    simulator, output = Path(simulator).resolve(), Path(output).resolve()
    if not simulator.is_dir():
        raise FileNotFoundError(f"Benchmark repository not found: {simulator}")
    if limit is not None and limit <= 0:
        raise ValueError("Evaluation limit must be positive.")
    weights = assemble_checkpoint(weights, noise_sidecar)
    cases = read_cases(CASE_DIRS[settings.benchmark] / f"{settings.benchmark}_cases.json.gz")
    total = len(cases)
    cases = cases if limit is None else cases[:limit]
    output.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(
        sim_root=simulator,
        output=output,
        timeout=timeout,
        continue_on_error=False,
    )
    with evaluation_state(native), (output / "episodes.jsonl").open("x") as stream:
        results, infrastructure_errors = torch.func.functional_call(
            _EvaluationCall(native),
            _checkpoint_bindings(native, weights),
            (settings, cases, args, stream, on_case),
            # _checkpoint_bindings already preserves ties without duplicate module paths.
            tie_weights=False,
        )
    summary = dict(
        summarize(results),
        model=settings.model,
        benchmark=settings.benchmark,
        selected_cases=len(cases),
        complete=len(results) == len(cases),
        infrastructure_errors=infrastructure_errors,
        full_population=len(cases) == total and len(results) == total,
        checkpoint=str(Path(checkpoint).resolve()),
        epoch=float(epoch),
        optimizer_step=int(step),
        evaluation_weights="exported_checkpoint",
        precision="checkpoint_dtypes",
        compile_action_infer=False,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
