"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Load FAR policies and predict or execute denormalized action chunks.
"""


from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, load_config
from .encoders import FrozenEncoder
from .model import FAR
from .preprocessing import observation_images
from .resources import read_tasks


def read_statistics(path):
    stats = json.loads(Path(path).read_text())["action"]["default"]
    mean = torch.tensor(stats["global_mean"], dtype=torch.float32)
    std = torch.tensor(stats["global_std"], dtype=torch.float32).clamp_min(1e-6)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("Nonfinite action statistics.")
    return mean, std


def load_head(head, path):
    """The released .pt files contain plain action-head state dictionaries."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    head.load_state_dict(state, strict=True)


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if torch.device(device).type == "cuda" else nullcontext()


class Policy:
    def __init__(self, benchmark, backbone, checkpoint=None, device="cuda", root=None):
        self.config = load_config(benchmark, backbone, root=root or ROOT, checkpoint=checkpoint)
        self.device = torch.device(device)
        self.benchmark = benchmark
        self.tasks = read_tasks(self.config["cases"])
        self.mean, self.std = read_statistics(self.config["statistics"])
        self.replan_steps = self.config["replan_steps"]
        if not 1 <= self.replan_steps <= self.config["model"]["horizon"]:
            raise ValueError("Replanning must fit within the trained action horizon.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = FAR(FrozenEncoder(self.config), self.config["model"])
        load_head(self.model.head, checkpoint or self.config["checkpoint"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.pending = deque()
        self.task = None

    def reset(self, task=None):
        self.pending.clear()
        self.task = task

    def task_id(self, task):
        if isinstance(task, (int, np.integer)):
            value = int(task)
        else:
            value = self.tasks[task]
        if not 0 <= value < self.config["model"]["num_tasks"]:
            raise ValueError("Task ID is outside the trained task set.")
        return value

    @torch.inference_mode()
    def predict_chunk(self, cameras, task):
        """Return the complete denormalized H x D action chunk as a NumPy array."""
        pixels = observation_images(cameras, self.benchmark).to(self.device)
        task_id = torch.tensor([self.task_id(task)], device=self.device)
        with autocast(self.device):
            prediction = self.model(pixels, task_id)[0].float().cpu()
        actions = prediction * self.std + self.mean
        if not actions.isfinite().all():
            raise FloatingPointError("The policy produced a nonfinite action.")
        return actions.numpy()

    def step(self, cameras=None, task=None):
        """Execute a chunk prefix; request new images only when the queue is empty."""
        if task is not None and task != self.task:
            self.reset(task)
        if not self.pending:
            if cameras is None or self.task is None:
                raise ValueError("A fresh chunk requires cameras and a task.")
            self.pending.extend(self.predict_chunk(cameras, self.task)[:self.replan_steps])
        return np.array(self.pending.popleft(), dtype=np.float32, copy=True)
