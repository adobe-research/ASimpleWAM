"""
Copyright © 2026 The FasterWAM Authors. All rights reserved.
"""

from __future__ import annotations
from typing import Optional, Sequence
import torch
import torch.nn as nn
from fastwam.models.wan22.wan_video_dit import modulate
from .wan_video_dit import rope_apply


class MoT(nn.Module):
    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (base_mod + t_mod).chunk(
            6, dim=chunk_dim
        )
        if has_seq:
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def _resolve_attention_masks(
        self, attention_mask: torch.Tensor | Sequence[torch.Tensor], expected_seq_len: int
    ) -> list[torch.Tensor]:
        if isinstance(attention_mask, torch.Tensor):
            attention_masks = [attention_mask] * self.num_layers
        else:
            attention_masks = list(attention_mask)
            if len(attention_masks) != self.num_layers:
                raise ValueError(
                    f"`attention_mask` must contain {self.num_layers} layers, got {len(attention_masks)}."
                )
        for layer_idx, layer_mask in enumerate(attention_masks):
            if not isinstance(layer_mask, torch.Tensor):
                raise ValueError(
                    f"`attention_mask[{layer_idx}]` must be torch.Tensor, got {type(layer_mask)}."
                )
            if layer_mask.ndim != 2:
                raise ValueError(
                    f"`attention_mask[{layer_idx}]` must be 2D [S,S], got shape {tuple(layer_mask.shape)}"
                )
            if layer_mask.shape[0] != layer_mask.shape[1]:
                raise ValueError(
                    f"`attention_mask[{layer_idx}]` must be square, got shape {tuple(layer_mask.shape)}"
                )
            if layer_mask.shape[0] != expected_seq_len:
                raise ValueError(
                    f"`attention_mask[{layer_idx}]` seq length mismatch: mask={layer_mask.shape[0]} vs expected_total={expected_seq_len}"
                )
        return attention_masks

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)
        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self, block, x: torch.Tensor, freqs: torch.Tensor, t_mod: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Build attention Q/K/V and the residual modulation state."""
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = self._split_modulation(
            block, t_mod
        )
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)
        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)
        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)
        return (q, k, v, x, gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def _apply_post(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        return self._apply_expert_post_block(
            block=block,
            residual_x=residual_x,
            mixed_attn_out=mixed_slice,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            context_payload=context_payload,
        )
