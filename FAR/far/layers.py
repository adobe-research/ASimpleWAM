"""
Copyright © 2024 The HuggingFace Team. All rights reserved.
"""

# Copyright 2024 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Action-transformer layers. Names retain compatibility with released weights.
#
# Adapted from the archived LeWAM transformer primitives (Apache-2.0).

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class MLP(nn.Module):
    def __init__(self, dim, hidden, output):
        super().__init__()
        # Keep the parameter indices used by the released checkpoints.
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.Identity(), nn.GELU(),
                                 nn.Linear(hidden, output))

    def forward(self, x):
        shape = x.shape[:-1]
        return self.net(x.reshape(-1, x.shape[-1])).reshape(*shape, -1)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, dim))

    def forward(self, t):
        frequency = torch.exp(-math.log(10000) * torch.arange(128, device=t.device).float() / 128)
        phase = t.float().unsqueeze(-1) * frequency
        embedding = torch.cat((phase.cos(), phase.sin()), -1)
        return self.net(embedding.to(self.net[0].weight.dtype))


class LayerFusion(nn.Module):
    def __init__(self, dim, layers, final_weight=0.7):
        super().__init__()
        self.pre_fusion_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.layer_logits = nn.Parameter(torch.zeros(layers, dim))
        with torch.no_grad():
            self.layer_logits[-1].fill_(math.log(final_weight * (layers - 1) / (1 - final_weight)))
        self.post_fusion_norm = nn.LayerNorm(dim)

    def forward(self, features):
        if len(features) != len(self.layer_logits):
            raise ValueError("The encoder returned the wrong number of feature layers.")
        weights = self.layer_logits.float().softmax(0)
        fused = torch.zeros_like(features[0], dtype=torch.float32)
        for feature, weight in zip(features, weights):
            fused = fused + self.pre_fusion_norm(feature.float()) * weight.view(1, 1, -1)
        return self.post_fusion_norm(fused)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta=10000):
        super().__init__()
        time = max(2, head_dim // 3) // 2 * 2
        height = max(2, (head_dim - time) // 2) // 2 * 2
        self.sizes = (time, height, head_dim - time - height)
        if any(size < 2 or size % 2 for size in self.sizes):
            raise ValueError("Each rotary axis needs a positive even dimension.")
        for axis, size in enumerate(self.sizes):
            self.register_buffer(f"frequency_{axis}",
                                 1 / theta ** (torch.arange(0, size, 2).float() / size),
                                 persistent=False)

    def forward(self, q, k, positions):
        def rotate(x):
            parts = []
            for axis, part in enumerate(x.split(self.sizes, -1)):
                phase = torch.outer(positions[:, axis].float(), getattr(self, f"frequency_{axis}"))
                phase = torch.cat((phase, phase), -1)[None, None]
                first, second = part.chunk(2, -1)
                half = torch.cat((-second, first), -1)
                parts.append(part * phase.cos().to(part.dtype) + half * phase.sin().to(part.dtype))
            return torch.cat(parts, -1)
        return rotate(q), rotate(k)


class Attention(nn.Module):
    def __init__(self, dim, heads, head_dim, dropout):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, head_dim, dropout
        inner = heads * head_dim
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * inner, bias=False)
        self.norm_q = nn.RMSNorm(inner, eps=1e-6)
        self.norm_k = nn.RMSNorm(inner, eps=1e-6)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x, mask, positions, rope):
        q, k, v = self.to_qkv(self.norm(x)).chunk(3, -1)
        q, k = self.norm_q(q), self.norm_k(k)
        batch, length = x.shape[:2]
        q, k, v = (value.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
                   for value in (q, k, v))
        q, k = rope(q, k, positions)
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask[None, None],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.to_out(output.transpose(1, 2).reshape(batch, length, -1))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, dim, heads, head_dim, hidden, dropout):
        super().__init__()
        self.attn = Attention(dim, heads, head_dim, dropout)
        self.mlp = FeedForward(dim, hidden, dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, condition, mask, positions, rope):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(condition).chunk(6, -1)
        x = x + gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1, mask, positions, rope)
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, head_dim, hidden, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(Block(dim, heads, head_dim, hidden, dropout) for _ in range(depth))
        self.gradient_checkpointing = False

    def forward(self, x, condition, mask, positions, rope):
        for block in self.layers:
            if self.training and self.gradient_checkpointing:
                x = checkpoint(block, x, condition, mask, positions, rope, use_reentrant=False)
            else:
                x = block(x, condition, mask, positions, rope)
        return self.norm(x)
