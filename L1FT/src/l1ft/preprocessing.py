"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Arrange camera images and normalize states and actions for each benchmark.
"""

import numpy as np
import torch
from PIL import Image


def resize(image, width, height, *, crop=False):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Cameras must be uint8 RGB arrays with shape [H,W,3].")
    value = Image.fromarray(image)
    if crop:
        scale = max(width / value.width, height / value.height)
        value = value.resize(
            (round(value.width * scale), round(value.height * scale)), Image.Resampling.BILINEAR
        )
        left, top = (value.width - width) // 2, (value.height - height) // 2
        value = value.crop((left, top, left + width, top + height))
    else:
        value = value.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(value, dtype=np.uint8)


def camera_image(cameras, settings):
    if settings.benchmark == "libero":
        if len(cameras) != 2:
            raise ValueError("LIBERO needs external and wrist RGB cameras.")
        return np.concatenate([resize(x, 224, 224, crop=True) for x in cameras], axis=1)
    if len(cameras) != 3:
        raise ValueError("RoboTwin needs head, left wrist and right wrist RGB cameras.")
    width, height = (256, 192) if settings.model == "imagewam" else (320, 256)
    head = resize(cameras[0], width, height)
    wrists = [resize(x, width // 2, height // 2) for x in cameras[1:]]
    return np.concatenate([head, np.concatenate(wrists, axis=1)], axis=0)


class Preprocessor:
    def __init__(self, settings, stats=None):
        from imagewam.normalizer import (
            SingleFieldLinearNormalizer,
            load_dataset_stats_from_json,
        )

        self.settings = settings
        data = load_dataset_stats_from_json(str(stats or settings.stats))
        mode = "min/max" if settings.benchmark == "libero" else "z-score"
        self.normalizers = {}
        for field in ("state", "action"):
            values = data[field]["default"]
            values = {
                k.removeprefix("global_"): v for k, v in values.items() if k.startswith("global_")
            }
            self.normalizers[field] = SingleFieldLinearNormalizer(stats=values, mode=mode)

    def inputs(self, cameras, state, device, dtype):
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.settings.state_dim,) or not np.isfinite(state).all():
            raise ValueError(f"Expected {self.settings.state_dim} finite state values.")
        image = camera_image(cameras, self.settings)
        image = (
            torch.from_numpy(image.copy())
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
        )
        image = image * (2.0 / 255.0) - 1.0
        proprio = self.normalizers["state"].forward(torch.from_numpy(state).unsqueeze(0))
        return image, proprio.to(device=device, dtype=dtype)

    def actions(self, normalized):
        values = normalized.detach().float().cpu()
        result = self.normalizers["action"].backward(values).numpy()
        expected = (self.settings.horizon, self.settings.action_dim)
        if result.shape != expected or not np.isfinite(result).all():
            raise ValueError(f"Expected finite action chunk {expected}, got {result.shape}.")
        return np.array(result, dtype=np.float32, copy=True)
