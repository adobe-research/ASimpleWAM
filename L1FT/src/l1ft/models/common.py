"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Share action inputs, flow-matching targets, and masked regression losses.
"""

import torch
from torch import nn


class ActionInput(nn.Module):
    def __init__(self, q0):
        super().__init__()
        self.register_buffer("q0", q0.detach().clone())
        self.rng_device = "cpu"

    def sample(self, shape, *, device, dtype, inference_seed=None):
        if tuple(shape[1:]) != tuple(self.q0.shape[1:]):
            raise ValueError(f"Expected action shape [B,{self.q0.shape[1]},{self.q0.shape[2]}].")
        return self.q0.expand(shape[0], -1, -1).to(device=device, dtype=dtype)


def flow_matching_inputs(clean, scheduler, *, device):
    """Draw noise, then return noisy samples, velocity targets, and timesteps."""
    noise = torch.randn_like(clean)
    timestep = scheduler.sample_training_t(
        batch_size=clean.shape[0], device=device, dtype=clean.dtype
    )
    noisy = scheduler.add_noise(clean, noise, timestep)
    target = scheduler.training_target(clean, noise, timestep)
    return noisy, target, timestep


def valid_mask(target, sample):
    mask = torch.ones_like(target, dtype=torch.bool)
    if sample.get("action_is_pad") is not None:
        mask &= ~sample["action_is_pad"].to(device=target.device, dtype=torch.bool)[:, :, None]
    if sample.get("action_dim_is_pad") is not None:
        pad = sample["action_dim_is_pad"].to(device=target.device, dtype=torch.bool)
        mask &= ~(pad[:, None, :] if pad.ndim == 2 else pad[None, None, :])
    return mask


def masked_regression(prediction, target, valid, *, squared=False, per_example=True):
    valid = torch.broadcast_to(
        valid.to(device=prediction.device, dtype=torch.bool), prediction.shape
    )
    difference = prediction.float() - target.float()
    error = difference.square() if squared else difference.abs()
    error = torch.where(valid, error, 0)
    if per_example:
        count = valid.flatten(1).sum(1)
        if (count == 0).any():
            raise ValueError("An example has no valid action coordinates.")
        return (error.flatten(1).sum(1) / count).mean()
    if not valid.any():
        raise ValueError("The batch has no valid action coordinates.")
    return error.sum() / valid.sum()
