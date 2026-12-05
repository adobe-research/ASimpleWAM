"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Align encoder features to a shared spatial grid, channel width, and layer count.
"""

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file


WIDTH = 1280


def depth_matrix(layers):
    if layers < 2:
        raise ValueError("A hierarchy needs at least two real taps")
    m = layers - 1
    matrix = torch.zeros(32, layers, dtype=torch.float64)
    for j in range(31):
        for i in range(m):
            matrix[j, i] = max(0, min((j + 1) * m, (i + 1) * 31)
                              - max(j * m, i * 31)) / m
    matrix[31, -1] = 1
    return matrix.float()


class Canonicalizer(nn.Module):
    def __init__(self, channels, maps_directory):
        super().__init__()
        self.channels = tuple(channels)
        weights = depth_matrix(len(channels))
        # Preserve encoder state-dict metadata; execution uses the sparse rows below.
        self.register_buffer("depth_weights", weights)
        self.depth_rows = [tuple((i, float(row[i])) for i in row.nonzero().flatten().tolist())
                           for row in weights[:-1]]
        for channel in sorted(set(channels)):
            if channel == WIDTH:
                continue
            path = Path(maps_directory) / f"channels_{channel}_to_1280.safetensors"
            matrix = load_file(str(path))["projection"]
            if tuple(matrix.shape) != (channel, WIDTH):
                raise ValueError("Incorrect fixed projection shape")
            self.register_buffer("projection_" + str(channel), matrix)

    @torch.no_grad()
    def align(self, tensor, index):
        channels = self.channels[index]
        if tensor.ndim == 5:
            if tensor.shape[2] != 1:
                raise ValueError("Only the singleton current frame is allowed")
            tensor = tensor[:, :, 0]
        if tensor.ndim == 4:
            if tensor.shape[1] != channels or min(tensor.shape[-2:]) < 16:
                raise ValueError("Unexpected native spatial feature")
            tensor = F.adaptive_avg_pool2d(tensor.float(), (16, 16)).flatten(2).transpose(1, 2)
        if tensor.ndim != 3 or tuple(tensor.shape[1:]) != (256, channels):
            raise ValueError(f"Tap {index} shape {tuple(tensor.shape)} != (B,256,{channels})")
        if channels != WIDTH:
            # Explicit FP32 also when the action head's surrounding autocast is on.
            with torch.autocast(tensor.device.type, enabled=False):
                tensor = tensor.float() @ getattr(self, "projection_" + str(channels))
        return tensor.to(torch.bfloat16)

    @torch.no_grad()
    def forward(self, aligned):
        if len(aligned) != len(self.channels):
            raise ValueError("Wrong number of real encoder taps")
        if len(aligned) == 32:
            return tuple(aligned)
        outputs = []
        # Integer-derived nonzero area weights; final native tap never leaks.
        for row in self.depth_rows:
            if len(row) == 1 and row[0][1] == 1:
                outputs.append(aligned[row[0][0]])
            else:
                value = sum(aligned[i].float() * weight for i, weight in row)
                outputs.append(value.to(torch.bfloat16))
        return (*outputs, aligned[-1])
