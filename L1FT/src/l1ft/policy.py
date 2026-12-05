"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Expose a common policy interface and manage action execution queues.
"""

from collections import deque

import torch

from .config import Settings
from .models.build import build_model
from .preprocessing import Preprocessor

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


class Policy:
    def __init__(
        self,
        model,
        benchmark,
        checkpoint=None,
        *,
        device="cuda",
        assets="assets",
        stats=None,
        compile_action_infer=True,
    ):
        self.settings = Settings(model, benchmark)
        self.model = build_model(
            self.settings, checkpoint or self.settings.checkpoint, device=device, assets=assets
        )
        self.processor = Preprocessor(self.settings, stats)
        # FastWAM's native regression endpoint implements the compiled action path.
        self.compile_action_infer = (
            compile_action_infer and model == "fastwam" and torch.device(device).type == "cuda"
        )
        self.queue = deque()

    @torch.inference_mode()
    def predict(self, cameras, state, instruction):
        image, proprio = self.processor.inputs(
            cameras, state, self.model.device, self.model.torch_dtype
        )
        inference_options = {"compile_action_infer": True} if self.compile_action_infer else {}
        result = self.model.infer_action(
            prompt=PROMPT.format(task=instruction),
            input_image=image,
            proprio=proprio,
            action_horizon=self.settings.horizon,
            num_inference_steps=1,
            seed=42,
            **inference_options,
        )
        return self.processor.actions(result["action"])

    def reset(self):
        self.queue.clear()

    def needs_observation(self):
        return not self.queue

    def step(self, cameras=None, state=None, instruction=None):
        if not self.queue:
            if cameras is None or state is None or instruction is None:
                raise ValueError("A new action chunk needs cameras, state and instruction.")
            self.queue.extend(self.predict(cameras, state, instruction)[: self.settings.replan])
        return self.queue.popleft().copy()
