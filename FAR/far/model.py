"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Predict action chunks from frozen visual features and task IDs.
"""


import torch
from torch import nn

from .layers import LayerFusion, MLP, RotaryEmbedding, TimestepEmbedder, Transformer


class Predictor(nn.Module):
    """Keep the module hierarchy expected by the action-head checkpoints."""

    def __init__(self, config):
        super().__init__()
        dim, hidden = config["width"], config["mlp_dim"]
        self.vision_fuser = LayerFusion(dim, config["feature_layers"], config.get("final_layer_weight", 0.7))
        self.task_embed = nn.Embedding(config["num_tasks"], dim)
        self.time_embedder = TimestepEmbedder(dim)
        self.rope = RotaryEmbedding(config["head_dim"])
        self.transformer = Transformer(dim, config["depth"], config["heads"],
                                       config["head_dim"], hidden, config.get("dropout", 0.0))
        self.action_proj = MLP(config["action_dim"], 4 * dim, dim)
        self.vision_proj = MLP(dim, 4 * dim, dim)
        self.action_head = MLP(dim, 4 * dim, config["action_dim"])


class ActionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.horizon, self.action_dim = config["horizon"], config["action_dim"]
        self.predictor = Predictor(config)
        self.action_queries = nn.Parameter(torch.randn(1, self.horizon, config["width"]) * 0.02)
        grid = config.get("grid_size", 16)
        patches = grid * grid
        ids = torch.arange(patches)
        vision = torch.stack((torch.zeros_like(ids), ids // grid, ids % grid), -1)
        ids = torch.arange(self.horizon)
        actions = torch.stack((ids, torch.full_like(ids, -1), torch.full_like(ids, -1)), -1)
        self.register_buffer("positions", torch.cat((vision, actions)), persistent=False)
        mask = torch.zeros(patches + self.horizon, patches + self.horizon, dtype=torch.bool)
        mask[:patches, :patches] = True
        mask[patches:, :patches] = True
        mask[patches:, patches:] = torch.ones(self.horizon, self.horizon, dtype=torch.bool).tril()
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, features, task_id):
        p = self.predictor
        with torch.autocast(features[0].device.type, enabled=False):
            fused = p.vision_fuser(features)
        vision = p.vision_proj(fused)
        batch, patches = vision.shape[:2]
        blanks = vision.new_zeros(batch, self.horizon, self.action_dim)
        actions = p.action_proj(blanks) + self.action_queries.to(vision.dtype)
        # The released head retains its learned zero-time embedding.
        zero_time = torch.zeros(batch, 1, device=vision.device)
        condition = p.time_embedder(zero_time) + p.task_embed(task_id).unsqueeze(1)
        condition = condition.expand(-1, patches + self.horizon, -1)
        hidden = p.transformer(torch.cat((vision, actions), 1), condition,
                               self.mask, self.positions, p.rope)
        with torch.autocast(hidden.device.type, enabled=False):
            return p.action_head(hidden[:, patches:].float())


class FAR(nn.Module):
    def __init__(self, encoder, model_config):
        super().__init__()
        self.head = ActionHead(model_config)
        self.encoder = encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, images, task_id):
        with torch.no_grad(), torch.autocast(images.device.type, enabled=False):
            features = self.encoder(images)
        return self.head(features, task_id)


def masked_l1(prediction, target, valid):
    """Average valid action elements within each example, then average examples."""
    error = (prediction.float() - target.float()).abs()
    weights = valid.to(error.dtype).expand_as(error)
    return ((error * weights).sum((-2, -1)) / weights.sum((-2, -1)).clamp_min(1)).mean()
