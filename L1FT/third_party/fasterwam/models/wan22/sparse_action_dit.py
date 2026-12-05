"""
Copyright © 2026 The FasterWAM Authors. All rights reserved.
"""

from typing import Any, Dict, Optional, Sequence
import torch
import torch.nn as nn
from fastwam.models.wan22.wan_video_dit import (
    DiTBlock,
    GateModule,
    SelfAttention,
    precompute_freqs_cis,
    sinusoidal_embedding_1d,
)

DEFAULT_SPARSE_MOT_CONDITION_LAYERS = (0, 4, 8, 12, 16, 20, 24, 28)


class ActionOnlyDiTBlock(nn.Module):
    """Action refinement block without text/context cross-attention."""

    def __init__(
        self, hidden_dim: int, attn_head_dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-06
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attn_head_dim = attn_head_dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.self_attn = SelfAttention(hidden_dim, attn_head_dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, hidden_dim) / hidden_dim**0.5)
        self.gate = GateModule()


class SparseActionDiT(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        noncondition_num_heads: int,
        condition_layers: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.noncondition_num_heads = noncondition_num_heads
        self.attn_head_dim = attn_head_dim
        self.condition_layers = self._normalize_condition_layers(condition_layers, num_layers)
        self.condition_layer_set = frozenset(self.condition_layers)
        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if noncondition_num_heads <= 0:
            raise ValueError(f"`noncondition_num_heads` must be > 0, got {noncondition_num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}")
        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6))
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                if layer_idx in self.condition_layer_set
                else ActionOnlyDiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=noncondition_num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for layer_idx in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, action_dim)
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1024)

    @staticmethod
    def _normalize_condition_layers(
        condition_layers: Optional[Sequence[int]], num_layers: int
    ) -> tuple[int, ...]:
        if condition_layers is None:
            condition_layers = DEFAULT_SPARSE_MOT_CONDITION_LAYERS
        if isinstance(condition_layers, (str, bytes)):
            raise ValueError(
                "`condition_layers` must be a sequence of layer indices, not a string."
            )
        normalized = []
        seen = set()
        for raw_idx in condition_layers:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ValueError(
                    f"`condition_layers` must contain integers in [0, {num_layers - 1}], got {raw_idx!r}."
                )
            if raw_idx < 0 or raw_idx >= num_layers:
                raise ValueError(
                    f"`condition_layers` indices out of range: got {raw_idx}, expected [0, {num_layers - 1}]."
                )
            if raw_idx in seen:
                raise ValueError(f"`condition_layers` contains duplicate layer index {raw_idx}.")
            seen.add(raw_idx)
            normalized.append(raw_idx)
        if normalized != sorted(normalized):
            raise ValueError("`condition_layers` must be sorted in ascending order.")
        return tuple(normalized)

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if action_tokens.ndim != 3:
            raise ValueError(
                f"`action_tokens` must be 3D [B, T, action_dim], got shape {tuple(action_tokens.shape)}"
            )
        if action_tokens.shape[2] != self.action_dim:
            raise ValueError(
                f"`action_tokens` last dim must be {self.action_dim}, got {action_tokens.shape[2]}"
            )
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}")
        if context.ndim != 3:
            raise ValueError(f"`context` must be 3D [B, L, D], got shape {tuple(context.shape)}")
        batch_size = action_tokens.shape[0]
        if context.shape[0] != batch_size:
            raise ValueError(
                f"Batch mismatch between action tokens and text context: {batch_size} vs {context.shape[0]}"
            )
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError("During training, action timestep length must match batch_size.")
            timestep = timestep.expand(batch_size)
        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), dtype=torch.bool, device=context.device
            )
        else:
            if context_mask.ndim != 2:
                raise ValueError(
                    f"`context_mask` must be 2D [B, L], got shape {tuple(context_mask.shape)}"
                )
            if context_mask.shape[0] != batch_size or context_mask.shape[1] != context.shape[1]:
                raise ValueError(
                    f"`context_mask` shape must match `context` shape [B, L], got {tuple(context_mask.shape)} vs {tuple(context.shape)}"
                )
        seq_len = action_tokens.shape[1]
        if seq_len > self.freqs.shape[0]:
            raise ValueError(
                f"Action token length {seq_len} exceeds RoPE cache {self.freqs.shape[0]}."
            )
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))
        tokens = self.action_encoder(action_tokens)
        context_emb = self.text_embedding(context)
        context_attn_mask = context_mask.unsqueeze(1).expand(-1, seq_len, -1)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)
        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "meta": {"batch_size": batch_size, "seq_len": seq_len},
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        return self.head(tokens)
