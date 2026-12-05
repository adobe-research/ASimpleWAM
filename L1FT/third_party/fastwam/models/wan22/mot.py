"""
Copyright © 2026 The FastWAM Authors. All rights reserved.
"""

from __future__ import annotations
from typing import Dict
import torch
import torch.nn as nn
from .wan_video_dit import flash_attention, modulate, rope_apply
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):
    def __init__(self, mixtures: Dict[str, nn.Module]):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")
        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim
        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    f"All experts must have same attn_head_dim; got {self.attn_head_dim} and {expert.attn_head_dim}"
                )
        logger.info(
            f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}"
        )
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(
                f"  Expert '{name}': num_params={sum((p.numel() for p in expert.parameters())) / 1000000000.0:.2f} B"
            )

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

    @staticmethod
    def _apply_expert_post_block_tensor(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
        x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask.unsqueeze(1))
        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        return block.gate(x, gate_mlp, block.ffn(mlp_input))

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

    def prefill_video_cache_tensor(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        video_attention_mask: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        expert = self.mixtures["video"]
        x = video_tokens
        cache_k_list: list[torch.Tensor] = []
        cache_v_list: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (
                self._build_expert_attention_io(
                    block=block, x=x, freqs=video_freqs, t_mod=video_t_mod
                )
            )
            mixed = flash_attention(
                q=q,
                k=k,
                v=v,
                num_heads=self.num_heads,
                ctx_mask=video_attention_mask.to(device=q.device),
            )
            x = self._apply_expert_post_block_tensor(
                block=block,
                residual_x=residual_x,
                mixed_attn_out=mixed,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                context=video_context,
                context_mask=video_context_mask,
            )
            cache_k_list.append(k)
            cache_v_list.append(v)
        return (cache_k_list, cache_v_list)

    def forward_action_with_video_cache_tensor(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        video_cache_k: list[torch.Tensor],
        video_cache_v: list[torch.Tensor],
        action_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (q_action, k_action, v_action, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (
                self._build_expert_attention_io(
                    block=block, x=x, freqs=action_freqs, t_mod=action_t_mod
                )
            )
            mixed = flash_attention(
                q=q_action,
                k=torch.cat([video_cache_k[layer_idx], k_action], dim=1),
                v=torch.cat([video_cache_v[layer_idx], v_action], dim=1),
                num_heads=self.num_heads,
                ctx_mask=action_attention_mask.to(device=q_action.device),
            )
            x = self._apply_expert_post_block_tensor(
                block=block,
                residual_x=residual_x,
                mixed_attn_out=mixed,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                context=action_context,
                context_mask=action_context_mask,
            )
        return x

    def _forward_joint_layer(
        self,
        video_block: nn.Module,
        action_block: nn.Module,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        action_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        action_t_mod: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (
            q_video,
            k_video,
            v_video,
            residual_video,
            gate_msa_video,
            shift_mlp_video,
            scale_mlp_video,
            gate_mlp_video,
        ) = self._build_expert_attention_io(
            block=video_block,
            x=video_tokens,
            freqs=video_freqs,
            t_mod=video_t_mod,
        )
        (
            q_action,
            k_action,
            v_action,
            residual_action,
            gate_msa_action,
            shift_mlp_action,
            scale_mlp_action,
            gate_mlp_action,
        ) = self._build_expert_attention_io(
            block=action_block,
            x=action_tokens,
            freqs=action_freqs,
            t_mod=action_t_mod,
        )
        mixed = flash_attention(
            q=torch.cat([q_video, q_action], dim=1),
            k=torch.cat([k_video, k_action], dim=1),
            v=torch.cat([v_video, v_action], dim=1),
            num_heads=self.num_heads,
            ctx_mask=attention_mask.to(device=q_video.device),
        )
        video_seq_len = video_tokens.shape[1]
        return (
            self._apply_expert_post_block_tensor(
                block=video_block,
                residual_x=residual_video,
                mixed_attn_out=mixed[:, :video_seq_len],
                gate_msa=gate_msa_video,
                shift_mlp=shift_mlp_video,
                scale_mlp=scale_mlp_video,
                gate_mlp=gate_mlp_video,
                context=video_context,
                context_mask=video_context_mask,
            ),
            self._apply_expert_post_block_tensor(
                block=action_block,
                residual_x=residual_action,
                mixed_attn_out=mixed[:, video_seq_len:],
                gate_msa=gate_msa_action,
                shift_mlp=shift_mlp_action,
                scale_mlp=scale_mlp_action,
                gate_mlp=gate_mlp_action,
                context=action_context,
                context_mask=action_context_mask,
            ),
        )

    def forward_joint_core(
        self,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        action_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        action_t_mod: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_video = video_tokens
        x_action = action_tokens
        for layer_idx in range(self.num_layers):
            x_video, x_action = self._forward_joint_layer(
                video_block=self.mixtures["video"].blocks[layer_idx],
                action_block=self.mixtures["action"].blocks[layer_idx],
                video_tokens=x_video,
                action_tokens=x_action,
                video_freqs=video_freqs,
                action_freqs=action_freqs,
                video_t_mod=video_t_mod,
                action_t_mod=action_t_mod,
                video_context=video_context,
                video_context_mask=video_context_mask,
                action_context=action_context,
                action_context_mask=action_context_mask,
                attention_mask=attention_mask,
            )
        return x_video, x_action
