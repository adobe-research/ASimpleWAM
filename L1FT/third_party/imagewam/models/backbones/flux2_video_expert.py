"""
Copyright © 2026 Yuyang "Alice.L". All rights reserved.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
from einops import rearrange, repeat


class Flux2VideoExpert(nn.Module):
    """ImageWAM video expert wrapper around the official FLUX.2 transformer."""

    block_protocol = "flux2"

    def __init__(self, transformer: nn.Module, variant: str):
        super().__init__()
        self.transformer = transformer
        self.variant = str(variant)
        self.double_blocks = transformer.double_blocks
        self.single_blocks = transformer.single_blocks
        self.hidden_dim = int(transformer.hidden_size)
        self.num_heads = int(transformer.num_heads)
        self.num_kv_heads = self.num_heads
        self.attn_head_dim = self.hidden_dim // self.num_heads
        self.double_layers = len(self.double_blocks)
        self.single_layers = len(self.single_blocks)

    @property
    def blocks(self):
        return list(self.double_blocks) + list(self.single_blocks)

    @staticmethod
    def build_txt_ids(
        batch_size: int,
        seq_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ids = torch.zeros(batch_size, seq_len, 4, device=device, dtype=dtype)
        ids[..., 3] = torch.arange(seq_len, device=device, dtype=dtype)[None, :]
        return ids

    @staticmethod
    def build_img_ids(
        batch_size: int,
        token_height: int,
        token_width: int,
        *,
        time_value: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ids = torch.zeros(token_height, token_width, 4, device=device, dtype=dtype)
        ids[..., 0] = float(time_value)
        ids[..., 1] = torch.arange(token_height, device=device, dtype=dtype)[:, None]
        ids[..., 2] = torch.arange(token_width, device=device, dtype=dtype)[None, :]
        return repeat(ids, "h w c -> b (h w) c", b=batch_size)

    @staticmethod
    def pack_latents(latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 4:
            raise ValueError(f"`latents` must be [B,C,H,W], got {tuple(latents.shape)}")
        return rearrange(latents, "b c h w -> b (h w) c")

    def pre_dit(
        self,
        ref_image_hidden_states: torch.Tensor,
        ref_img_ids: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        x: torch.Tensor | None = None,
        target_img_ids: torch.Tensor | None = None,
    ) -> Dict[str, Any]:
        if ref_image_hidden_states.ndim != 3:
            raise ValueError(
                "`ref_image_hidden_states` must be FLUX.2 image tokens [B,N,128], "
                f"got {tuple(ref_image_hidden_states.shape)}"
            )
        if context.ndim != 3:
            raise ValueError(f"`context` must be [B,L,D], got {tuple(context.shape)}")
        batch_size, cond_len = ref_image_hidden_states.shape[:2]
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be [B], got {tuple(timestep.shape)}")
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if timestep.shape[0] != batch_size:
            raise ValueError(
                f"`timestep` length must match batch size {batch_size}, got {timestep.shape[0]}"
            )

        transformer = self.transformer
        # Empty targets preserve the released contiguous prefix materialization.
        if x is None:
            x = ref_image_hidden_states.new_zeros(batch_size, 0, ref_image_hidden_states.shape[-1])
            target_img_ids = ref_img_ids.new_zeros(batch_size, 0, ref_img_ids.shape[-1])
        if x.ndim != 3 or x.shape[0] != batch_size:
            raise ValueError("Target image tokens must be [B,N,C] and match the reference batch.")
        if target_img_ids is None:
            raise ValueError("Target image tokens require target_img_ids.")
        img_tokens = torch.cat([ref_image_hidden_states, x], dim=1)
        img_ids = torch.cat([ref_img_ids, target_img_ids], dim=1)

        from flux2.model import timestep_embedding

        vec = transformer.time_in(timestep_embedding(timestep, 256))
        txt = transformer.txt_in(context)
        img = transformer.img_in(img_tokens)
        txt_ids = self.build_txt_ids(
            batch_size=batch_size,
            seq_len=txt.shape[1],
            device=img.device,
            dtype=img_ids.dtype,
        )
        txt_pe = transformer.pe_embedder(txt_ids)
        img_pe = transformer.pe_embedder(img_ids)
        double_mod_img = transformer.double_stream_modulation_img(vec)
        double_mod_txt = transformer.double_stream_modulation_txt(vec)
        single_mod, _ = transformer.single_stream_modulation(vec)

        if context_mask is None:
            text_mask = torch.ones(batch_size, txt.shape[1], device=img.device, dtype=torch.bool)
        else:
            text_mask = context_mask.to(device=img.device, dtype=torch.bool)

        return {
            "tokens": {"txt": txt, "img": img},
            "freqs": {"txt": txt_pe, "img": img_pe},
            "t_mod": {
                "vec": vec,
                "double_img": double_mod_img,
                "double_txt": double_mod_txt,
                "single": single_mod,
            },
            "txt_len": int(txt.shape[1]),
            "cond_len": cond_len,
            "target_len": int(x.shape[1]),
            "text_mask": text_mask,
        }

    def post_dit(self, tokens: Dict[str, torch.Tensor], pre_state: Dict[str, Any]) -> torch.Tensor:
        img = tokens["img"] if isinstance(tokens, dict) else tokens
        cond_len = int(pre_state["cond_len"])
        target_len = int(pre_state["target_len"])
        target = img[:, cond_len : cond_len + target_len]
        return self.transformer.final_layer(target, pre_state["t_mod"]["vec"])
