"""
Copyright © 2026 The FastWAM Authors. All rights reserved.
"""

import torch
from .io import ModelConfig, hash_model_file, load_state_dict
from .state_dict_converters import wan_video_vae_state_dict_converter
from ..wan_video_text_encoder import WanTextEncoder
from ..wan_video_vae import WanVideoVAE38

WAN22_MODEL_REGISTRY = [
    {
        "model_hash": "9c8818c2cbea55eca56c7b447df170da",
        "model_name": "wan_video_text_encoder",
        "model_class": WanTextEncoder,
    },
    {
        "model_hash": "e1de6c02cdac79f8b739f4d3698cd216",
        "model_name": "wan_video_vae",
        "model_class": WanVideoVAE38,
        "state_dict_converter": wan_video_vae_state_dict_converter,
    },
]


def _load_registered_model(path, model_name: str, torch_dtype: torch.dtype, device: str):
    model_hash = hash_model_file(path)
    matched_config = None
    for config in WAN22_MODEL_REGISTRY:
        if config["model_hash"] == model_hash and config["model_name"] == model_name:
            matched_config = config
            break
    if matched_config is None:
        raise ValueError(
            f"Cannot detect model type for {model_name}. File: {path}. Model hash: {model_hash}. This standalone package follows DiffSynth hash-based loading."
        )
    model_class = matched_config["model_class"]
    state_dict_converter = matched_config.get("state_dict_converter")
    import torch.nn.init as _init

    _saved_init = {
        _n: getattr(_init, _n)
        for _n in (
            "kaiming_uniform_",
            "kaiming_normal_",
            "xavier_uniform_",
            "xavier_normal_",
            "trunc_normal_",
            "normal_",
            "uniform_",
        )
        if hasattr(_init, _n)
    }

    def _skip_init(tensor, *args, **kwargs):
        with torch.no_grad():
            return tensor.zero_()

    for _n in _saved_init:
        setattr(_init, _n, _skip_init)
    try:
        model = model_class()
    finally:
        for _n, _fn in _saved_init.items():
            setattr(_init, _n, _fn)
    state_dict = load_state_dict(path, torch_dtype=torch_dtype, device="cpu")
    if state_dict_converter is not None:
        state_dict = state_dict_converter(state_dict)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device=device, dtype=torch_dtype)
    return model


def _resolve_configs(model_id: str, tokenizer_model_id: str):
    text_config = ModelConfig(
        model_id=model_id, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"
    )
    vae_config = ModelConfig(model_id=model_id, origin_file_pattern="Wan2.2_VAE.pth")
    tokenizer_config = ModelConfig(
        model_id=tokenizer_model_id, origin_file_pattern="google/umt5-xxl/"
    )
    return (text_config, vae_config, tokenizer_config)
