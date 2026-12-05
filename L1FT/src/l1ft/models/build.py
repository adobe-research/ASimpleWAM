"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Build the three models and load checkpoint weights and frozen encoders.
"""

import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate import init_empty_weights

from ..config import Settings
from .common import ActionInput

CONDITION_LAYERS = (0, 4, 8, 12, 16, 20, 24, 28)
ACTION_ENDPOINTS = {
    "fastwam": "fastwam_regression_v1",
    "imagewam": "imagewam_nfe1_v1",
    "fasterwam": "fasterwam_nfe1_v1",
}
REGRESSION_QUERY_KEY = "mixtures.action.regression_queries"


def wan_architecture(settings):
    """One shared Wan configuration; FasterWAM replaces its action/cache blocks."""
    family = "fasterwam" if settings.model == "fasterwam" else "fastwam"
    prefix = family + ".models.wan22."
    Video = importlib.import_module(prefix + "wan_video_dit").WanVideoDiT
    video_kwargs = dict(
        has_image_input=False,
        patch_size=(1, 2, 2),
        in_dim=48,
        hidden_dim=3072,
        ffn_dim=14336,
        freq_dim=256,
        text_dim=4096,
        out_dim=48,
        num_heads=24,
        attn_head_dim=128,
        num_layers=30,
        eps=1e-6,
        seperated_timestep=True,
        require_clip_embedding=False,
        require_vae_embedding=False,
        fuse_vae_embedding_in_latents=True,
        video_attention_mask_mode="first_frame_causal",
    )
    action_kwargs = dict(
        action_dim=settings.action_dim,
        hidden_dim=1024,
        ffn_dim=4096,
        num_heads=24,
        attn_head_dim=128,
        num_layers=30,
        text_dim=4096,
        freq_dim=256,
        eps=1e-6,
    )
    with init_empty_weights():
        video = Video(**video_kwargs)
        if family == "fastwam":
            Action = importlib.import_module(prefix + "action_dit").ActionDiT
            MoT = importlib.import_module(prefix + "mot").MoT
            mot = MoT({"video": video, "action": Action(**action_kwargs)})
        else:
            Action = importlib.import_module(prefix + "sparse_action_dit").SparseActionDiT
            MoT = importlib.import_module(prefix + "sparse_mot").SparseMoT
            action = Action(
                **action_kwargs, noncondition_num_heads=8, condition_layers=CONDITION_LAYERS
            )
            mot = MoT(
                {"video": video, "action": action},
                condition_layers=CONDITION_LAYERS,
                video_kv_fusion="interval_weighted_sum",
            )
    return mot


def image_architecture(settings):
    from flux2.model import Flux2, Klein4BParams
    from imagewam.models.backbones.action_dit_flux2 import ActionDiTFlux2
    from imagewam.models.backbones.flux2_video_expert import Flux2VideoExpert
    from imagewam.models.backbones.mot import MoT

    with init_empty_weights():
        video = Flux2VideoExpert(Flux2(Klein4BParams()), "klein-base-4b")
        action = ActionDiTFlux2(action_dim=settings.action_dim)
        return MoT(
            {"video": video, "action": action},
            gqa_implementation="repeat",
            force_flash_attention=False,
        )


def _fixed_input_settings(metadata):
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("format_version")) is not int
        or metadata["format_version"] != 2
    ):
        raise ValueError("Expected _l1ft format_version=2 metadata.")
    settings = Settings(metadata.get("model"), metadata.get("benchmark"))
    if (
        metadata.get("action_input") != "fixed"
        or metadata.get("action_endpoint") != ACTION_ENDPOINTS[settings.model]
    ):
        raise ValueError("Fixed-input checkpoint metadata has an incompatible action endpoint.")
    if metadata.get("noise_file") != "fixed_noise.pt":
        raise ValueError("Checkpoint metadata must specify noise_file='fixed_noise.pt'.")
    return settings


def _validate_noise(noise, settings):
    shapes = {"action": (1, settings.horizon, settings.action_dim)}
    if settings.model == "fasterwam":
        spatial = (14, 28) if settings.benchmark == "libero" else (24, 20)
        shapes["video"] = (1, 48, 3, *spatial)
    if set(noise) != set(shapes):
        raise ValueError(f"Expected fixed noise tensors {sorted(shapes)}, got {sorted(noise)}.")
    for name, shape in shapes.items():
        tensor = noise[name]
        if not torch.is_tensor(tensor) or not tensor.is_floating_point() or tensor.shape != shape:
            raise ValueError(f"Fixed {name} noise must be a floating tensor with shape {shape}.")


def assemble_checkpoint(state, sidecar):
    """Validate the model/noise pair and bind its tensors for native computation."""
    if not isinstance(state, dict):
        raise ValueError("Expected a model.pt state dictionary.")
    settings = _fixed_input_settings(state.get("_l1ft"))
    required = {"mot", "proprio_encoder", "_l1ft"}
    allowed = set(required)
    if settings.model == "imagewam":
        required.add("vae")
        allowed.update(("vae", "frozen_text_encoder"))
    if not required.issubset(state) or not set(state).issubset(allowed):
        raise ValueError(f"Expected model.pt components {sorted(required)} with no inline noise.")
    if not isinstance(state["mot"], dict) or not isinstance(state["proprio_encoder"], dict):
        raise ValueError(
            "Version 2 checkpoints require mot and proprio_encoder state dictionaries."
        )
    if REGRESSION_QUERY_KEY in state["mot"]:
        raise ValueError("model.pt cannot contain inline action noise.")
    if any(
        not isinstance(state[key], dict) for key in ("vae", "frozen_text_encoder") if key in state
    ):
        raise ValueError("Frozen encoders must be state dictionaries.")
    if (
        not isinstance(sidecar, dict)
        or type(sidecar.get("format_version")) is not int
        or sidecar["format_version"] != 1
    ):
        raise ValueError("Expected fixed noise sidecar format_version=1.")
    if (sidecar.get("model"), sidecar.get("benchmark")) != (settings.model, settings.benchmark):
        raise ValueError("Fixed noise sidecar model/benchmark differs from its checkpoint.")
    noise = {
        key: value
        for key, value in sidecar.items()
        if key not in {"format_version", "model", "benchmark"}
    }
    _validate_noise(noise, settings)
    noise = {name: tensor.detach() for name, tensor in noise.items()}
    state = dict(state)
    if settings.model == "fastwam":
        state["mot"] = dict(state["mot"], **{REGRESSION_QUERY_KEY: noise["action"]})
    elif settings.model == "imagewam":
        state["action_input"] = {"q0": noise["action"]}
    else:
        state.update(fixed_action_noise=noise["action"], fixed_video_noise=noise["video"])
    return state


def load_tensor_file(path):
    path = Path(path)
    if path.name != "model.pt":
        raise ValueError("Load a model.pt checkpoint with its fixed_noise.pt sidecar.")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    sidecar = torch.load(
        path.with_name("fixed_noise.pt"), map_location="cpu", weights_only=True, mmap=True
    )
    return assemble_checkpoint(state, sidecar)


def load_wan_encoders(assets, device):
    # The two Wan backbones share exactly the same frozen VAE and UMT5 encoder.
    from fastwam.models.wan22.helpers.loader import _resolve_configs, _load_registered_model
    from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(Path(assets).resolve() / "wan")
    os.environ["DIFFSYNTH_DOWNLOAD_SOURCE"] = "huggingface"
    text, vae, tokenizer = _resolve_configs("Wan-AI/Wan2.2-TI2V-5B", "Wan-AI/Wan2.1-T2V-1.3B")
    for config in (text, vae, tokenizer):
        config.download_if_necessary()
    return (
        _load_registered_model(vae.path, "wan_video_vae", torch.bfloat16, device),
        _load_registered_model(text.path, "wan_video_text_encoder", torch.bfloat16, device),
        HuggingfaceTokenizer(name=tokenizer.path, seq_len=128, clean="whitespace"),
    )


def load_image_encoders(state, settings, assets, device):
    from flux2.autoencoder import AutoEncoder, AutoEncoderParams
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    with init_empty_weights():
        vae = AutoEncoder(AutoEncoderParams())
    if "vae" in state:
        vae_state = state["vae"]
    else:
        from .initialization import load_pretrained_image_vae

        vae_state = load_pretrained_image_vae(assets)
    vae.load_state_dict(vae_state, strict=True, assign=True)
    spec = Path(assets) / "Qwen3-4B"
    local_spec = spec.is_dir()
    spec = str(spec) if local_spec else "Qwen/Qwen3-4B"
    cache = {"cache_dir": str(Path(assets).resolve() / "huggingface")}
    if not local_spec:
        # Tested tokenizer/config revision; local user-supplied assets remain supported.
        cache["revision"] = "1cfa9a7208912126459214e8b04321603b3df60c"
    if "frozen_text_encoder" in state:
        with init_empty_weights():
            text = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(spec, **cache))
        text.load_state_dict(state["frozen_text_encoder"], strict=True, assign=True)
        text.tie_weights()
    else:
        text = AutoModelForCausalLM.from_pretrained(spec, torch_dtype=torch.bfloat16, **cache)
    text = text.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    encoder = SimpleNamespace(
        model=text,
        tokenizer=AutoTokenizer.from_pretrained(spec, **cache),
        max_length=settings.context_length,
    )
    return vae.to(device=device, dtype=torch.bfloat16), encoder


def build_model(settings, checkpoint, *, device="cuda", assets="assets"):
    return _build_model(settings, load_tensor_file(checkpoint), device=device, assets=assets)


def build_training_model(settings, checkpoint, *, device="cuda", assets="assets", seed=42):
    """Keep pretrained initialization separate from strict released-policy loading."""
    from .initialization import load_initial_state

    state = load_initial_state(settings, checkpoint, seed=seed)
    return _build_model(settings, state, device=device, assets=assets)


def _build_model(settings, state, *, device, assets):
    metadata = state["_l1ft"]
    saved_settings = _fixed_input_settings(metadata)
    if (saved_settings.model, saved_settings.benchmark) != (settings.model, settings.benchmark):
        raise ValueError("Checkpoint model/benchmark differs from the requested setting.")
    proprio_shape = tuple(state["proprio_encoder"]["weight"].shape)
    if proprio_shape[1] != settings.state_dim:
        raise ValueError(
            f"Checkpoint state dimension {proprio_shape[1]} differs from {settings.benchmark}."
        )
    mot = (
        image_architecture(settings) if settings.model == "imagewam" else wan_architecture(settings)
    )
    if settings.model == "fastwam":
        mot.mixtures["action"].register_buffer(
            "regression_queries", state["mot"][REGRESSION_QUERY_KEY].detach()
        )
    mot.load_state_dict(state["mot"], strict=True, assign=True)
    # Preserve each saved dtype, especially FasterWAM's FP32 fusion logits.
    mot.to(device=device)
    model_kwargs = dict(
        video_expert=mot.mixtures["video"],
        action_expert=mot.mixtures["action"],
        mot=mot,
        proprio_dim=settings.state_dim,
        device=device,
        torch_dtype=torch.bfloat16,
    )
    if settings.model == "imagewam":
        from .imagewam import ImageOneStep

        vae, text = load_image_encoders(state, settings, assets, device)
        native = ImageOneStep(
            vae=vae,
            text_encoder=text,
            text_dim=7680,
            loss_lambda_video=0.5,
            qwen_context_len=settings.context_length,
            pack_proprio_after_text=True,
            **model_kwargs,
        )
    else:
        from .fastwam import FastOneStep
        from .fasterwam import FasterOneStep

        vae, text, tokenizer = load_wan_encoders(assets, device)
        cls = FastOneStep if settings.model == "fastwam" else FasterOneStep
        kwargs = (
            {"action_train_shift": 1.0, "action_infer_shift": 1.0}
            if settings.model == "fastwam"
            else {"mot_action_video_attention_layers": CONDITION_LAYERS}
        )
        native = cls(
            vae=vae,
            text_encoder=text,
            tokenizer=tokenizer,
            text_dim=4096,
            **model_kwargs,
            **kwargs,
        )
        if settings.model == "fastwam":
            native.action_objective = "regression_l1"
            (
                native.regression_timestep,
                native.regression_output_scale,
                native.regression_output_skip,
            ) = 1000.0, -1.0, 1.0
            # Set up native training here, including direct training_loss() calls.
            native._vae_encode_compiled = native.vae.model.encode
    native.proprio_encoder.load_state_dict(state["proprio_encoder"], strict=True)
    if settings.model == "fasterwam":
        native.setup_action_input(settings.benchmark, state)
    elif settings.model == "imagewam":
        native.lqft_input = ActionInput(state["action_input"]["q0"]).to(device)
    native.eval().requires_grad_(False)
    if settings.model == "imagewam":
        native.text_encoder.model.eval().requires_grad_(False)
    native.release_settings = settings
    return native


def export_weights(model):
    """Return the model.pt and fixed_noise.pt dictionaries for this native model."""
    result = {}
    for name in ("mot", "proprio_encoder"):
        result[name] = {}
        for key, value in getattr(model, name).state_dict().items():
            if name == "mot" and key == REGRESSION_QUERY_KEY:
                continue
            dtype = torch.float32 if "video_kv_fusion_logits" in key else torch.bfloat16
            result[name][key] = value.detach().to(device="cpu", dtype=dtype)
    settings = model.release_settings
    if model.release_settings.model == "imagewam":
        result["vae"] = model.vae.state_dict()
        result["frozen_text_encoder"] = model.text_encoder.model.state_dict()
    result["_l1ft"] = {
        "format_version": 2,
        "model": settings.model,
        "benchmark": settings.benchmark,
        "action_input": "fixed",
        "action_endpoint": ACTION_ENDPOINTS[settings.model],
        "noise_file": "fixed_noise.pt",
    }
    if settings.model == "fastwam":
        noise = {"action": model.mot.mixtures["action"].regression_queries.to(torch.bfloat16)}
    elif settings.model == "imagewam":
        noise = {"action": model.lqft_input.q0}
    else:
        noise = {"action": model.fixed_action_noise, "video": model.fixed_video_noise}
    _validate_noise(noise, settings)
    sidecar = {
        "format_version": 1,
        "model": settings.model,
        "benchmark": settings.benchmark,
        **{key: value.detach().to(device="cpu").clone() for key, value in noise.items()},
    }
    return result, sidecar
