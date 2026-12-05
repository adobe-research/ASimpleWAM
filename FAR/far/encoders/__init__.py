"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Load frozen visual encoders and extract aligned image features.
"""

import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open

from .alignment import Canonicalizer

TAP_CHANNELS = {
    "ijepa_h_control": [1280] * 32,
    "vjepa2_h": [1280] * 32,
    "dinov3_h": [1280] * 32,
    "dinov3_7b": [4096] * 40,
    "wan2_2_5b_i2v_vae": [160, 320, 640, 640, 640, 640, 48],
    "minimax_h3_base_i2v_vae": [128, 256, 256, 512, 512, 1024, 24],
    "flux2_klein_4b_vae": [128, 256, 512, 512, 512, 512, 128],
}


def load_retained(module, path, prefixes):
    with safe_open(str(path), framework="pt", device="cpu") as file:
        state = {key: file.get_tensor(key) for key in file.keys() if key.startswith(prefixes)}
    module.load_state_dict(state, strict=True, assign=True)


class WanEncoder(nn.Module):
    def __init__(self, path):
        super().__init__()
        from ._native.wan_vae import Encoder3d, CausalConv3d
        with torch.device("meta"):
            self.encoder = Encoder3d(dim=160, z_dim=96, dim_mult=[1, 2, 4, 4],
                                     num_res_blocks=2, temperal_downsample=[False, True, True])
            self.conv1 = CausalConv3d(96, 96, 1)
        if (path / "encoder.safetensors").exists():
            load_retained(self, path / "encoder.safetensors", ("encoder.", "conv1."))
        else:
            state = torch.load(path / "Wan2.2_VAE.pth", map_location="cpu", weights_only=True, mmap=True)
            retained = {k: v for k, v in state.items() if k.startswith(("encoder.", "conv1."))}
            self.load_state_dict(retained, strict=True, assign=True)
        from ._native import wan_vae
        stats = json.loads(Path(wan_vae.__file__).with_name("wan_stats.json").read_text())
        self.register_buffer("latent_mean", torch.tensor(stats["mean"]).view(1, 48, 1, 1, 1))
        self.register_buffer("latent_std", torch.tensor(stats["std"]).view(1, 48, 1, 1, 1))

    def taps(self):
        return [*self.encoder.downsamples, self.encoder.middle[0], self.encoder.middle[2]]

    def forward(self, image):
        from ._native.wan_vae import patchify, count_conv3d
        cache = [None] * count_conv3d(self.encoder)
        try:
            hidden = self.encoder(patchify(image.unsqueeze(2), 2), feat_cache=cache, feat_idx=[0])
            mean = self.conv1(hidden).chunk(2, dim=1)[0]
            return (mean - self.latent_mean) / self.latent_std
        finally:
            cache.clear()


class H3Encoder(nn.Module):
    def __init__(self, path):
        super().__init__()
        from ._native.h3.vae_cnn import EncoderFCN3D
        path = path / "FL2VA/video_vae"
        conf = json.loads((path / "source/config.json").read_text())
        args = {key: conf[key] for key in (
            "ch", "ch_mult", "space_down", "time_down", "num_res_blocks", "in_channels",
            "z_channels", "padding_mode", "padding_mode_t", "use_t_isolated_gn")}
        if conf["zq_ch_encoder"] is not None:
            raise ValueError("The released H3 encoder does not use latent conditioning")
        args.update(double_z=True, causal=conf["causal_encoder"])
        with torch.device("meta"):
            self.encoder = EncoderFCN3D(**args)
            self.quant_conv = nn.Conv3d(conf["z_channels"] * 2, conf["embed_dim"] * 2, 1)
        weights = path / "source/encoder.safetensors"
        load_retained(self, weights if weights.exists() else path / "source/model.safetensors",
                      ("encoder.", "quant_conv."))
        wrapper = json.loads((path / "config.json").read_text())
        self.register_buffer("latent_mean", torch.tensor(wrapper["latents_mean"]).view(1, 24, 1, 1, 1))
        self.register_buffer("latent_std", torch.tensor(wrapper["latents_std"]).view(1, 24, 1, 1, 1))

    def taps(self):
        return [*(self.encoder.down[i].downsample for i in range(4)),
                self.encoder.down[4].block[1], self.encoder.down[5].block[1]]

    def forward(self, image):
        mean = self.quant_conv(self.encoder(image.unsqueeze(2))).chunk(2, dim=1)[0]
        return (mean - self.latent_mean) / self.latent_std


class FluxEncoder(nn.Module):
    def __init__(self, path):
        super().__init__()
        from diffusers import AutoencoderKLFlux2
        path = path / "vae"
        conf = json.loads((path / "config.json").read_text())
        with torch.device("meta"):
            native = AutoencoderKLFlux2.from_config(conf)
        self.encoder, self.quant_conv, self.bn = native.encoder, native.quant_conv, native.bn
        weights = path / "encoder.safetensors"
        load_retained(self, weights if weights.exists() else path / "diffusion_pytorch_model.safetensors",
                      ("encoder.", "quant_conv.", "bn."))
        self.eps = conf["batch_norm_eps"]

    def taps(self):
        return [*self.encoder.down_blocks,
                self.encoder.mid_block.resnets[0], self.encoder.mid_block.resnets[1]]

    def forward(self, image):
        mean = self.quant_conv(self.encoder(image)).chunk(2, dim=1)[0]
        b, c, h, w = mean.shape
        if (c, h, w) != (32, 32, 32):
            raise ValueError("FLUX latent must have native 32 channels and stride 8")
        packed = mean.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
        packed = packed.reshape(b, c * 4, h // 2, w // 2)
        return ((packed - self.bn.running_mean.view(1, -1, 1, 1)) /
                (self.bn.running_var.view(1, -1, 1, 1) + self.eps).sqrt())


class FrozenEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.name = name = config["encoder"]
        path = Path(config["encoder_path"])
        if not path.is_dir():
            raise FileNotFoundError(
                f"Frozen encoder not installed: {path}. "
                f"Run: python scripts/download_assets.py --backbone {config['backbone']}"
            )
        channels = TAP_CHANNELS[name]
        self.canonicalizer = Canonicalizer(channels, config["maps_directory"])
        self._captured = None
        self.strip_tokens = 0
        if name in {"ijepa_h_control", "vjepa2_h", "dinov3_h", "dinov3_7b"}:
            from transformers import IJepaModel, VJEPA2Model, DINOv3ViTModel
            cls = IJepaModel if name == "ijepa_h_control" else (
                VJEPA2Model if name == "vjepa2_h" else DINOv3ViTModel)
            model, loading = cls.from_pretrained(
                str(path), local_files_only=True, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", output_loading_info=True)
            if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError("Strict pretrained ViT loading failed: " + str(loading))
            if name == "vjepa2_h":
                self.backbone = model.encoder
                taps = self.backbone.layer
                del model.predictor
            else:
                self.backbone = model
                taps = model.encoder.layer if name == "ijepa_h_control" else model.layer
            if name.startswith("dinov3"):
                self.strip_tokens = 1 + model.config.num_register_tokens
                if self.strip_tokens != 5:
                    raise ValueError("DINO needs one CLS and four register tokens")
            if len(taps) != len(channels):
                raise ValueError("ViT depth differs from the locked checkpoint")
            self.backbone.to(torch.bfloat16)
            # A20 replaces only the last raw hook with the native final-normalized
            # encoder output. Preserve that readout convention for every ViT.
            taps = list(taps)[:-1]
        else:
            cls = {"wan2_2_5b_i2v_vae": WanEncoder,
                   "minimax_h3_base_i2v_vae": H3Encoder,
                   "flux2_klein_4b_vae": FluxEncoder}[name]
            self.backbone = cls(path).float()
            taps = self.backbone.taps()
        for index, layer in enumerate(taps):
            layer.register_forward_hook(self._hook(index))
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()
        if config.get("single_frame_conv2d", False):
            if name not in {"wan2_2_5b_i2v_vae", "minimax_h3_base_i2v_vae"}:
                raise ValueError("Single-frame convolution is only supported for the registered causal VAEs.")
            from .single_frame import specialize
            specialize(self.backbone, name)

    def _hook(self, index):
        def capture(module, args, output):
            if self._captured is None:
                return
            feature = output[0] if isinstance(output, tuple) else output
            if self.strip_tokens:
                feature = feature[:, self.strip_tokens:]
            self._captured[index] = self.canonicalizer.align(feature, index)
        return capture

    @torch.no_grad()
    def forward(self, current):
        if self.training or any(p.requires_grad for p in self.parameters()):
            raise AssertionError("Visual encoder must stay frozen and in eval mode")
        if self._captured is not None:
            raise RuntimeError("Concurrent calls to one encoder are not allowed")
        count = len(TAP_CHANNELS[self.name])
        self._captured = [None] * count
        try:
            if self.name == "ijepa_h_control":
                final = self.backbone(pixel_values=current, interpolate_pos_encoding=True).last_hidden_state
            else:
                image = F.interpolate(current.float(), (256, 256), mode="bilinear",
                                      align_corners=False, antialias=True)
                if self.name in {"vjepa2_h", "dinov3_h", "dinov3_7b", "minimax_h3_base_i2v_vae"}:
                    image = (image.add(1).mul(0.5) - self.imagenet_mean) / self.imagenet_std
                if self.name == "vjepa2_h":
                    video = image.to(torch.bfloat16).unsqueeze(1).expand(-1, 2, -1, -1, -1)
                    final = self.backbone(pixel_values_videos=video).last_hidden_state
                elif self.name.startswith("dinov3"):
                    final = self.backbone(pixel_values=image.to(torch.bfloat16)).last_hidden_state[:, self.strip_tokens:]
                else:
                    final = self.backbone(image)
            self._captured[-1] = self.canonicalizer.align(final, count - 1)
            if any(feature is None for feature in self._captured):
                raise AssertionError("One or more native feature taps did not execute")
            return self.canonicalizer(self._captured)
        finally:
            self._captured = None
