"""
Copyright © 2026 The FasterWAM Authors. All rights reserved.
"""

from __future__ import annotations
from typing import Dict, Optional, Sequence
import torch
import torch.nn as nn
from fastwam.utils.logging_config import get_logger
from .sparse_action_dit import SparseActionDiT
from .mot import MoT
from fastwam.models.wan22.wan_video_dit import flash_attention

logger = get_logger(__name__)


class SparseMoT(MoT):
    """Sparse mixed-attention MoT with lightweight action-only refinement layers."""

    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        condition_layers: Optional[Sequence[int]] = None,
        video_kv_fusion: str = "interval_weighted_sum",
        video_kv_fusion_init: str = "current_layer",
    ):
        nn.Module.__init__(self)
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")
        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        video_expert = self.mixtures["video"]
        action_expert = self.mixtures["action"]
        self.num_layers = len(video_expert.blocks)
        self.action_num_layers = len(action_expert.blocks)
        self.num_heads = int(video_expert.num_heads)
        self.attn_head_dim = int(video_expert.attn_head_dim)
        if self.action_num_layers != self.num_layers:
            raise ValueError(
                f"SparseMoT requires equal video/action depth: {self.num_layers} vs {self.action_num_layers}."
            )
        if int(action_expert.attn_head_dim) != self.attn_head_dim:
            raise ValueError(
                f"SparseActionDiT `attn_head_dim` must match video expert: {action_expert.attn_head_dim} vs {self.attn_head_dim}."
            )
        self.condition_layers = SparseActionDiT._normalize_condition_layers(
            condition_layers, self.num_layers
        )
        self.condition_layer_set = frozenset(self.condition_layers)
        self.video_kv_fusion = self._normalize_video_kv_fusion(video_kv_fusion)
        self.video_kv_fusion_init = self._normalize_video_kv_fusion_init(video_kv_fusion_init)
        self.condition_intervals = self._build_condition_intervals(self.condition_layers)
        self._condition_layer_to_interval_idx = {
            layer_idx: interval_idx
            for (interval_idx, layer_idx) in enumerate(self.condition_layers)
        }
        if (
            hasattr(action_expert, "condition_layers")
            and tuple(action_expert.condition_layers) != self.condition_layers
        ):
            raise ValueError(
                f"SparseMoT `condition_layers` must match SparseActionDiT condition layers: {list(self.condition_layers)} vs {list(action_expert.condition_layers)}."
            )
        for layer_idx, block in enumerate(action_expert.blocks):
            expected_heads = (
                int(action_expert.num_heads)
                if layer_idx in self.condition_layer_set
                else int(action_expert.noncondition_num_heads)
            )
            if int(block.num_heads) != expected_heads:
                raise ValueError(
                    f"Action block {layer_idx} has num_heads={block.num_heads}, expected {expected_heads}."
                )
            if layer_idx in self.condition_layer_set:
                if int(block.num_heads) != self.num_heads:
                    raise ValueError(
                        f"Condition action block {layer_idx} must match video heads: {block.num_heads} vs {self.num_heads}."
                    )
                if not hasattr(block, "cross_attn") or not hasattr(block, "norm3"):
                    raise ValueError(
                        f"Condition action block {layer_idx} must include cross_attn and norm3."
                    )
            elif hasattr(block, "cross_attn") or hasattr(block, "norm3"):
                raise ValueError(
                    f"Non-condition action block {layer_idx} must not include cross_attn/norm3."
                )
        self.video_kv_fusion_logits = nn.ParameterList()
        ref_param = next(video_expert.parameters(), None)
        logit_device = ref_param.device if ref_param is not None else torch.device("cpu")
        for interval in self.condition_intervals:
            logits = torch.full((len(interval),), -6.0, dtype=torch.float32, device=logit_device)
            logits[-1] = 0.0
            self.video_kv_fusion_logits.append(nn.Parameter(logits))
        logger.info(
            "Initialized SparseMoT with layers=%d, condition_layers=%s, condition_heads=%d, noncondition_heads=%d, video_kv_fusion=%s",
            self.num_layers,
            list(self.condition_layers),
            int(action_expert.num_heads),
            int(action_expert.noncondition_num_heads),
            self.video_kv_fusion,
        )
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(
                "  Expert '%s': num_params=%.2f B",
                name,
                sum((p.numel() for p in expert.parameters())) / 1000000000.0,
            )

    @staticmethod
    def _normalize_video_kv_fusion(video_kv_fusion: str) -> str:
        if video_kv_fusion != "interval_weighted_sum":
            raise ValueError(
                f"`video_kv_fusion` must be 'interval_weighted_sum', got {video_kv_fusion!r}."
            )
        return video_kv_fusion

    @staticmethod
    def _normalize_video_kv_fusion_init(video_kv_fusion_init: str) -> str:
        if video_kv_fusion_init != "current_layer":
            raise ValueError(
                f"`video_kv_fusion_init` must be 'current_layer', got {video_kv_fusion_init!r}."
            )
        return video_kv_fusion_init

    @staticmethod
    def _build_condition_intervals(condition_layers: Sequence[int]) -> tuple[tuple[int, ...], ...]:
        intervals = []
        prev_layer = -1
        for condition_layer in condition_layers:
            intervals.append(tuple(range(prev_layer + 1, condition_layer + 1)))
            prev_layer = condition_layer
        return tuple(intervals)

    def _fuse_video_kv(
        self, condition_layer: int, interval_kv: Sequence[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        interval_idx = self._condition_layer_to_interval_idx[condition_layer]
        expected_len = len(self.condition_intervals[interval_idx])
        if len(interval_kv) != expected_len:
            raise ValueError(
                f"Condition layer {condition_layer} expected {expected_len} interval K/V entries, got {len(interval_kv)}."
            )
        logits = self.video_kv_fusion_logits[interval_idx]
        weights = torch.softmax(logits, dim=0)
        fused_k = None
        fused_v = None
        for weight, layer_kv in zip(weights, interval_kv):
            if "k" not in layer_kv or "v" not in layer_kv:
                raise ValueError("Each interval K/V entry must contain `k` and `v`.")
            k = layer_kv["k"]
            v = layer_kv["v"]
            layer_weight = weight.to(device=k.device, dtype=k.dtype)
            weighted_k = k * layer_weight
            weighted_v = v * layer_weight.to(device=v.device, dtype=v.dtype)
            fused_k = weighted_k if fused_k is None else fused_k + weighted_k
            fused_v = weighted_v if fused_v is None else fused_v + weighted_v
        if fused_k is None or fused_v is None:
            raise ValueError(f"Condition layer {condition_layer} has an empty K/V interval.")
        return {"k": fused_k, "v": fused_v}

    def _mixed_attention_with_num_heads(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        num_heads: int,
    ) -> torch.Tensor:
        attn_mask = None if attention_mask is None else attention_mask.to(device=q_cat.device)
        return flash_attention(q=q_cat, k=k_cat, v=v_cat, num_heads=num_heads, ctx_mask=attn_mask)

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[Optional[dict[str, torch.Tensor]]]:
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                f"`video_attention_mask` seq length mismatch: mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )
        video_expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[Optional[dict[str, torch.Tensor]]] = [None] * self.num_layers
        interval_kv: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = video_expert.blocks[layer_idx]
            (q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (
                self._build_expert_attention_io(
                    block=block, x=x, freqs=video_freqs, t_mod=video_t_mod
                )
            )
            interval_kv.append({"k": k, "v": v})
            mixed = self._mixed_attention_with_num_heads(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
                num_heads=self.num_heads,
            )
            x = self._apply_post(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            if layer_idx in self.condition_layer_set:
                kv_cache[layer_idx] = self._fuse_video_kv(layer_idx, interval_kv)
                interval_kv = []
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[Optional[dict[str, torch.Tensor]]],
        attention_mask: torch.Tensor | Sequence[torch.Tensor],
        video_seq_len: int,
    ) -> torch.Tensor:
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} video layers, got {len(video_kv_cache)}."
            )
        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        attention_masks = self._resolve_attention_masks(
            attention_mask, expected_seq_len=total_seq_len
        )
        action_expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = action_expert.blocks[layer_idx]
            (q_action, k_action, v_action, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (
                self._build_expert_attention_io(
                    block=block, x=x, freqs=action_freqs, t_mod=action_t_mod
                )
            )
            if layer_idx in self.condition_layer_set:
                layer_attention_mask = attention_masks[layer_idx]
                action_attention_mask = layer_attention_mask[
                    video_seq_len:total_seq_len, :total_seq_len
                ]
                layer_cache = video_kv_cache[layer_idx]
                if layer_cache is None:
                    raise ValueError(f"`video_kv_cache[{layer_idx}]` must contain fused video K/V.")
                if "k" not in layer_cache or "v" not in layer_cache:
                    raise ValueError(f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`.")
                k_video = layer_cache["k"]
                v_video = layer_cache["v"]
                if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                    raise ValueError(
                        f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                    )
                mixed = self._mixed_attention_with_num_heads(
                    q_cat=q_action,
                    k_cat=torch.cat([k_video, k_action], dim=1),
                    v_cat=torch.cat([v_video, v_action], dim=1),
                    attention_mask=action_attention_mask,
                    num_heads=self.num_heads,
                )
                context_payload = action_context_payload
            else:
                mixed = self._mixed_attention_with_num_heads(
                    q_cat=q_action,
                    k_cat=k_action,
                    v_cat=v_action,
                    attention_mask=None,
                    num_heads=int(block.num_heads),
                )
                context_payload = None
            x = self._apply_post(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                mixed_slice=mixed,
                context_payload=context_payload,
            )
        return x
