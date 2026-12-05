"""
Copyright © 2026 MiniMax. All rights reserved.
"""

# SPDX-License-Identifier: Apache-2.0
# The unconditioned causal CNN encoder from the MiniMax H3 visual VAE.
import os

from torch import nn
import torch.nn.functional as F

from .conv import Conv3d
from .norm import get_group_norm_3d


class Downsample3D(nn.Module):
    def __init__(self, in_channels, out_channels, time_stride=1, space_stride=2,
                 padding_mode="zeros", padding_mode_t=None, causal=True):
        super().__init__()
        self.space_stride = space_stride
        assert time_stride in [1, 2]
        assert space_stride in [1, 2, 3]
        self.conv = Conv3d(
            in_channels, out_channels, kernel_size=3, padding=(1, 0, 0),
            stride=(time_stride, space_stride, space_stride), padding_mode=padding_mode,
            padding_mode_t=padding_mode_t, causal=causal,
        )
        self.pad_mode = self.conv.pad_mode

    def forward(self, x):
        if self.space_stride == 2:
            x = F.pad(x, (0, 1, 0, 1, 0, 0), mode=self.pad_mode)
        return self.conv(x)


class ResnetBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, padding_mode="zeros", padding_mode_t=None,
                 causal=True, use_t_isolated_gn=False):
        super().__init__()
        self.use_fused_norm = (
            os.environ.get("MINIMAX_H3_USE_FUSED_NORM", "false").lower() == "true"
        )
        self.norm1 = get_group_norm_3d(in_channels, use_t_isolated_gn)
        self.norm2 = get_group_norm_3d(out_channels, use_t_isolated_gn)
        conv_kwargs = dict(padding_mode=padding_mode, padding_mode_t=padding_mode_t, causal=causal)
        self.conv1 = Conv3d(in_channels, out_channels, kernel_size=3, padding=1, **conv_kwargs)
        self.conv2 = Conv3d(out_channels, out_channels, kernel_size=3, padding=1, **conv_kwargs)
        if in_channels != out_channels:
            self.nin_shortcut = Conv3d(in_channels, out_channels, kernel_size=1, **conv_kwargs)

    def forward(self, x):
        h = self.norm1(x) if self.use_fused_norm else F.silu(self.norm1(x))
        h = self.conv1(h)
        h = self.norm2(h) if self.use_fused_norm else F.silu(self.norm2(h))
        h = self.conv2(h)
        if hasattr(self, "nin_shortcut"):
            x = self.nin_shortcut(x)
        return x + h


class EncoderFCN3D(nn.Module):
    def __init__(self, ch, ch_mult, space_down, time_down, num_res_blocks, in_channels,
                 z_channels, double_z=False, padding_mode="zeros", padding_mode_t=None,
                 causal=True, use_t_isolated_gn=False):
        super().__init__()
        num_levels = len(ch_mult)
        if isinstance(num_res_blocks, int):
            num_res_blocks = [num_res_blocks] * num_levels
        self.use_fused_norm = (
            os.environ.get("MINIMAX_H3_USE_FUSED_NORM", "false").lower() == "true"
        )
        block_mid = [ch * mult for mult in ch_mult]
        block_in = [block_mid[0]] + block_mid[:-1]
        conv_kwargs = dict(padding_mode=padding_mode, padding_mode_t=padding_mode_t, causal=causal)
        self.conv_in = Conv3d(in_channels, block_in[0], kernel_size=3, padding=1, **conv_kwargs)
        self.down = nn.ModuleList()
        for level in range(num_levels):
            down = nn.Module()
            down.block = nn.ModuleList()
            for block in range(num_res_blocks[level]):
                down.block.append(ResnetBlock3D(
                    in_channels=block_in[level] if block == 0 else block_mid[level],
                    out_channels=block_mid[level], use_t_isolated_gn=use_t_isolated_gn,
                    **conv_kwargs,
                ))
            if space_down[level] * time_down[level] > 1:
                down.downsample = Downsample3D(
                    block_mid[level], block_mid[level], time_stride=time_down[level],
                    space_stride=space_down[level], **conv_kwargs,
                )
            self.down.append(down)
        self.norm_out = get_group_norm_3d(block_mid[-1], use_t_isolated_gn)
        self.conv_out = Conv3d(
            block_mid[-1], 2 * z_channels if double_z else z_channels,
            kernel_size=3, padding=1, **conv_kwargs,
        )

    def forward(self, x):
        x = self.conv_in(x)
        for down in self.down:
            for block in down.block:
                x = block(x)
            if hasattr(down, "downsample"):
                x = down.downsample(x)
        x = self.norm_out(x) if self.use_fused_norm else F.silu(self.norm_out(x))
        return self.conv_out(x)
