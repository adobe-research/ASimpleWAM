"""
Copyright © 2026 The FasterWAM Authors. All rights reserved.
"""

from fastwam.models.wan22.inference import WanInferenceBase
from .sparse_action_dit import SparseActionDiT as ActionDiT
from typing import Optional, Sequence
import torch
import torch.nn as nn
from fastwam.utils.logging_config import get_logger
from .mot import MoT
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


class FasterWAM(WanInferenceBase):
    """Sparse action inference conditioned on all video latent tokens."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        mot_action_video_attention_layers: Optional[Sequence[int]] = None,
        video_train_shift: float = 5.0,
        action_train_shift: float = 5.0,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        self.dit = self.mot
        self.mot_action_video_attention_layers = self._normalize_mot_action_video_attention_layers(
            mot_action_video_attention_layers, num_layers=int(self.mot.num_layers)
        )
        if self.mot_action_video_attention_layers is None:
            self._mot_action_video_attention_layer_set = frozenset(range(int(self.mot.num_layers)))
            logger.info(
                "MoT Action->Video attention is enabled for all %d layers.",
                int(self.mot.num_layers),
            )
        else:
            self._mot_action_video_attention_layer_set = frozenset(
                self.mot_action_video_attention_layers
            )
            logger.info(
                "MoT Action->Video attention enabled at layers %s (disabled elsewhere).",
                list(self.mot_action_video_attention_layers),
            )
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps, shift=video_infer_shift
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps, shift=action_infer_shift
        )
        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps, shift=video_train_shift
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps, shift=action_train_shift
        )
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.to(self.device)

    @staticmethod
    def _normalize_mot_action_video_attention_layers(
        layer_indices: Optional[Sequence[int]], num_layers: int
    ) -> Optional[tuple[int, ...]]:
        if layer_indices is None:
            return None
        if isinstance(layer_indices, (str, bytes)):
            raise ValueError(
                "`mot_action_video_attention_layers` must be a sequence of layer indices, not a string."
            )
        normalized = []
        seen = set()
        for raw_idx in layer_indices:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ValueError(
                    f"`mot_action_video_attention_layers` must contain integers in [0, {num_layers - 1}], got {raw_idx!r}."
                )
            if raw_idx < 0 or raw_idx >= num_layers:
                raise ValueError(
                    f"`mot_action_video_attention_layers` indices out of range: got {raw_idx}, expected [0, {num_layers - 1}]."
                )
            if raw_idx in seen:
                raise ValueError(
                    f"`mot_action_video_attention_layers` contains duplicate layer index {raw_idx}."
                )
            seen.add(raw_idx)
            normalized.append(raw_idx)
        return tuple(sorted(normalized))

    @torch.no_grad()
    def _build_video_attention_mask(
        self, video_seq_len: int, video_tokens_per_frame: int, device: torch.device
    ) -> torch.Tensor:
        return self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )

    @torch.no_grad()
    def _build_mot_attention_masks(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> list[torch.Tensor]:
        total_seq_len = video_seq_len + action_seq_len
        base_mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)
        base_mask[:video_seq_len, :video_seq_len] = self._build_video_attention_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        base_mask[video_seq_len:, video_seq_len:] = True

        attention_masks = []
        for layer_idx in range(int(self.mot.num_layers)):
            layer_mask = base_mask.clone()
            if layer_idx in self._mot_action_video_attention_layer_set:
                layer_mask[video_seq_len:, :video_seq_len] = True
            attention_masks.append(layer_mask)
        return attention_masks

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False):
        """Keep FasterWAM's native per-video VAE batching and shared Wan weights."""
        if tiled:
            raise NotImplementedError("Tiled encoding is not allowed yet.")
        # The shared FastWAM VAE disables its legacy encode() wrapper.
        # Apply FasterWAM's original per-video loop to the underlying encoder.
        return torch.stack(
            [
                self.vae.model.encode(video.unsqueeze(0).to(self.device), self.vae.scale).squeeze(0)
                for video in video_tensor
            ]
        )
