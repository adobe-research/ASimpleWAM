"""
Copyright © 2026 MiniMax. All rights reserved.
"""

# SPDX-License-Identifier: Apache-2.0
# Torch-native normalization for the unconditioned MiniMax H3 encoder.
import os

import torch
from torch import nn
import torch.nn.functional as F


def _merge_time_to_batch(x):
    batch, channels, depth, height, width = x.shape
    return x.permute(0, 2, 1, 3, 4).contiguous().view(batch * depth, channels, 1, height, width)


def _split_time_from_batch(x, batch):
    batch_depth, channels, _, height, width = x.shape
    depth = batch_depth // batch
    return x.view(batch, depth, channels, height, width).permute(0, 2, 1, 3, 4).contiguous()


class FusedGroupNorm3D(nn.Module):
    """Preserve the upstream fused-norm path using native PyTorch operations."""

    def __init__(self, num_channels, use_t_isolated_gn=False):
        super().__init__()
        self.use_t_isolated_gn = use_t_isolated_gn
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        need_reshape = self.use_t_isolated_gn and x.dim() == 5
        batch = x.shape[0] if need_reshape else None
        if need_reshape:
            x = _merge_time_to_batch(x)
        x = F.group_norm(x, 32, weight=self.weight, bias=self.bias, eps=1e-6)
        x = F.silu(x)
        return _split_time_from_batch(x, batch) if need_reshape else x


class TemporalIsolatedGroupNorm(nn.GroupNorm):
    def forward(self, x):
        if x.dim() == 5:
            batch = x.shape[0]
            x = _merge_time_to_batch(x)
            return _split_time_from_batch(super().forward(x), batch)
        return super().forward(x)


def get_group_norm_3d(num_channels, use_t_isolated_gn=False):
    if os.environ.get("MINIMAX_H3_USE_FUSED_NORM", "false").lower() == "true":
        return FusedGroupNorm3D(num_channels, use_t_isolated_gn)
    norm_cls = TemporalIsolatedGroupNorm if use_t_isolated_gn else nn.GroupNorm
    return norm_cls(num_groups=32, num_channels=num_channels, eps=1e-6, affine=True)
