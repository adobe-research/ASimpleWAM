"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Memory-mapped demonstration frames with episode-bounded action chunks.
"""

from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .policy import read_statistics


class Demonstrations(Dataset):
    """One sample per frame, normalized with the same statistics as inference."""

    def __init__(self, directory, config):
        self.root = Path(directory)
        manifest = json.loads((self.root / "episodes.json").read_text())
        if manifest["benchmark"] != config["benchmark"]:
            raise ValueError("Demonstrations and policy use different benchmarks.")
        self.episodes = manifest["episodes"]
        if not self.episodes or any(episode["frames"] < 1 for episode in self.episodes):
            raise ValueError("The demonstration dataset is empty.")
        self.ends = np.cumsum([episode["frames"] for episode in self.episodes])
        self.horizon = config["model"]["horizon"]
        self.action_dim = config["model"]["action_dim"]
        self.mean, self.std = read_statistics(config["statistics"])
        self.cache = OrderedDict()

    def __len__(self):
        return int(self.ends[-1])

    def __getstate__(self):
        # Each DataLoader worker opens its own memory maps lazily.
        return {**self.__dict__, "cache": OrderedDict()}

    def _load_episode(self, episode_id):
        episode = self.episodes[episode_id]
        if episode_id not in self.cache:
            directory = self.root / episode["path"]
            self.cache[episode_id] = tuple(np.load(directory / name, mmap_mode="r")
                                           for name in ("images.npy", "actions.npy"))
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(episode_id)
        images, actions = self.cache[episode_id]
        if images.dtype != np.uint16 or images.shape[1:] != (3, 224, 224):
            raise ValueError("Prepared images must contain BF16 bits in NCHW uint16 arrays.")
        if actions.shape != (episode["frames"], self.action_dim) or len(images) != len(actions):
            raise ValueError("Prepared image/action episode lengths or action dimensions differ.")
        return images, actions

    def __getitem__(self, index):
        episode_id = int(np.searchsorted(self.ends, index, side="right"))
        episode = self.episodes[episode_id]
        local = int(index - (self.ends[episode_id - 1] if episode_id else 0))
        images, actions = self._load_episode(episode_id)
        positions = local + np.arange(self.horizon)
        valid = torch.from_numpy((positions < len(actions))[:, None])
        # Repeat the last action beyond the episode; the loss excludes that padding.
        target = torch.from_numpy(np.array(actions[positions.clip(max=len(actions) - 1)], dtype=np.float32))
        return {
            "images": torch.from_numpy(np.array(images[local])).view(torch.bfloat16),
            "actions": (target - self.mean) / self.std,
            "valid": valid,
            "task_id": torch.tensor(episode["task_id"], dtype=torch.long),
        }
