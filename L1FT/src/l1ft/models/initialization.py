"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Initialize L1FT from complete upstream WAM weights or a saved L1FT model/noise pair.
"""

from pathlib import Path
import zipfile

import torch

from .build import ACTION_ENDPOINTS, REGRESSION_QUERY_KEY, load_tensor_file


def load_pretrained_image_vae(assets):
    """Load the frozen FLUX.2 AE omitted by upstream ImageWAM checkpoints."""
    from safetensors.torch import load_file

    directory = Path(assets) / "flux2"
    path = directory / "ae.safetensors"
    upstream_path = directory / "FLUX.2-dev/ae.safetensors"
    if not path.is_file() and upstream_path.is_file():
        path = upstream_path
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(
            "black-forest-labs/FLUX.2-dev",
            filename="ae.safetensors",
            revision="e8af80c9dd820ab07ee4171d024f03e5c4b3024b",
            local_dir=directory,
        ))
    return load_file(str(path), device="cpu")


def _fixed_noise(settings, seed):
    """Match upstream CPU FP32 noise draws without advancing the training RNG."""
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("The initialization seed must be an integer in [0, 2**63).")

    def draw(shape):
        # Upstream FasterWAM starts video and action generators from the same seed.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        value = torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")
        return value if settings.model == "imagewam" else value.to(torch.bfloat16)

    action = draw((1, settings.horizon, settings.action_dim))
    if settings.model == "fastwam":
        return {"regression_queries": action}
    if settings.model == "imagewam":
        return {"action_input": {"q0": action}}
    spatial = (14, 28) if settings.benchmark == "libero" else (24, 20)
    return {
        "fixed_action_noise": action,
        "fixed_video_noise": draw((1, 48, 3, *spatial)),
    }


def load_initial_state(settings, checkpoint, *, seed=42):
    """Read upstream save_checkpoint() weights; never restore optimizer state.

    Released L1FT checkpoints retain their saved noise and strict loading contract.
    Native ImageWAM checkpoints omit frozen encoders; the builder supplies them.
    """
    path = Path(checkpoint)
    state = torch.load(
        path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path)
    )
    if not isinstance(state, dict):
        raise ValueError("Expected a WAM checkpoint with mot and proprio_encoder dictionaries.")
    if "_l1ft" in state:
        result = load_tensor_file(path)
        metadata = result["_l1ft"]
        if (metadata["model"], metadata["benchmark"]) != (settings.model, settings.benchmark):
            raise ValueError("Checkpoint model/benchmark differs from the requested setting.")
        return result

    components = {"mot", "proprio_encoder"}
    if settings.model == "imagewam":
        components.update(name for name in ("vae", "frozen_text_encoder") if name in state)
    allowed = components | {
        "step", "torch_dtype", "optimizer", "checkpoint_format", "save_trainable_only"
    }
    if not {"mot", "proprio_encoder"}.issubset(state) or set(state) - allowed:
        raise ValueError(
            "Expected a complete upstream WAM checkpoint with mot and proprio_encoder; "
            "video-only, flat state dictionaries, and inline L1FT noise are unsupported."
        )
    checkpoint_format = state.get("checkpoint_format", "full")
    if checkpoint_format not in ("full", "lora_merged") or (
        state.get("save_trainable_only", False) and checkpoint_format != "lora_merged"
    ):
        raise ValueError("Initialization requires full WAM weights, not a trainable-only adapter.")
    for name in components:
        tensors = state[name]
        if not isinstance(tensors, dict) or not tensors or any(
            not isinstance(key, str) or not torch.is_tensor(value)
            for key, value in tensors.items()
        ):
            raise ValueError(f"Checkpoint {name} must be a nonempty tensor state dictionary.")
    if REGRESSION_QUERY_KEY in state["mot"]:
        raise ValueError("Inline L1FT noise requires a versioned model.pt/fixed_noise.pt pair.")
    proprio = state["proprio_encoder"]
    text_dim = 7680 if settings.model == "imagewam" else 4096
    shapes = {"weight": (text_dim, settings.state_dim), "bias": (text_dim,)}
    if set(proprio) != set(shapes):
        raise ValueError("Checkpoint proprio_encoder must contain exactly weight and bias.")
    for name, shape in shapes.items():
        if tuple(proprio[name].shape) != shape or not proprio[name].is_floating_point():
            raise ValueError(
                f"Checkpoint proprio_encoder {name} must be a floating tensor with shape {shape} "
                f"for {settings.model}/{settings.benchmark}."
            )

    # Retain all pretrained tensors without remapping or reinitializing parameters.
    result = {name: state[name] for name in components}
    result["_l1ft"] = {
        "format_version": 2,
        "model": settings.model,
        "benchmark": settings.benchmark,
        "action_input": "fixed",
        "action_endpoint": ACTION_ENDPOINTS[settings.model],
        "noise_file": "fixed_noise.pt",
    }
    noise = _fixed_noise(settings, seed)
    if settings.model == "fastwam":
        result["mot"] = dict(state["mot"], **{REGRESSION_QUERY_KEY: noise["regression_queries"]})
    else:
        result.update(noise)
    return result
