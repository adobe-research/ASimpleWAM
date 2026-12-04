"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Compose and normalize benchmark cameras for demonstrations and live observations.
"""


import numpy as np
import torch
from torch.nn import functional as F


def preprocess(cameras, benchmark):
    """BCHW uint8 RGB cameras -> BCHW normalized BF16 images at 224 x 224."""
    expected = 2 if benchmark == "LIBERO" else 3
    if len(cameras) != expected or any(x.ndim != 4 or x.shape[1] != 3 or x.dtype != torch.uint8 for x in cameras):
        raise ValueError(f"{benchmark} requires {expected} BCHW uint8 RGB cameras.")
    if len({x.shape[0] for x in cameras}) != 1:
        raise ValueError("Camera batch sizes differ.")
    sizes = [(224, 224)] * 2 if benchmark == "LIBERO" else [(256, 320), (128, 160), (128, 160)]
    images = [F.interpolate(x.float().div(255), size=size, mode="bilinear",
                            align_corners=False, antialias=True) for x, size in zip(cameras, sizes)]
    if benchmark == "LIBERO":
        image = torch.cat(images, -1)
    else:
        image = torch.cat((images[0], torch.cat(images[1:], -1)), -2)
    image = (image.clamp(0, 1) - 0.5) / 0.5
    return F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False,
                         antialias=True).to(torch.bfloat16).contiguous()


def observation_images(cameras, benchmark):
    tensors = [torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).unsqueeze(0) for x in cameras]
    return preprocess(tensors, benchmark)


def shift_cameras(images, pixels=4):
    """Independent random shifts of the two LIBERO views after composition."""
    if pixels == 0:
        return images
    views = images.chunk(2, -1)
    result = []
    for view in views:
        batch, channels, height, width = view.shape
        padded = F.pad(view, (pixels,) * 4, mode="replicate")
        offsets = torch.randint(2 * pixels + 1, (batch, 2), device=view.device)
        rows = torch.arange(height, device=view.device)[None] + offsets[:, :1]
        cols = torch.arange(width, device=view.device)[None] + offsets[:, 1:]
        selected = padded.gather(2, rows[:, None, :, None].expand(batch, channels, height, width + 2 * pixels))
        result.append(selected.gather(3, cols[:, None, None].expand(batch, channels, height, width)))
    return torch.cat(result, -1)
