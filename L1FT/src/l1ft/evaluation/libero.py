"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Manage LIBERO episodes and simulator observations.
"""

import json
import os
from pathlib import Path
import sys

from .common import libero_action, libero_observation


class Environment:
    def __init__(self, root, case, output):
        root = Path(root).resolve()
        base = root / "libero/libero"
        output.mkdir(parents=True, exist_ok=True)
        paths = {
            "benchmark_root": str(base),
            "bddl_files": str(base / "bddl_files"),
            "init_states": str(base / "init_files"),
            "assets": str(base / "assets"),
            "datasets": str(output / "datasets"),
        }
        (output / "config.yaml").write_text(json.dumps(paths))
        os.environ["LIBERO_CONFIG_PATH"] = str(output)
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
        sys.path.insert(0, str(root))
        import torch
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()[case["suite"]](task_order_index=0)
        task = suite.get_task(case["task_id"])
        if task.name != case["task_name"] or task.language != case["instruction"]:
            raise ValueError("LIBERO task differs from the recorded evaluation case.")
        initial_file = base / "init_files" / task.problem_folder / task.init_states_file
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(base / "bddl_files" / task.problem_folder / task.bddl_file),
            camera_heights=case["camera_resolution"],
            camera_widths=case["camera_resolution"],
            render_gpu_device_id=int(os.environ["MUJOCO_EGL_DEVICE_ID"]),
        )
        self.env.seed(case["seed"])
        self.env.reset()
        # These are trusted official benchmark NumPy state records.
        states = torch.load(initial_file, map_location="cpu", weights_only=False)
        self.current = self.env.set_init_state(states[case["initial_state_index"]])
        for _ in range(case["settle_steps"]):
            self.current, _, _, _ = self.env.step([0, 0, 0, 0, 0, 0, -1])
        self.steps = 0

    def observation(self):
        return libero_observation(self.current)

    def step(self, action):
        self.current, _, done, _ = self.env.step(libero_action(action))
        self.steps += 1
        return bool(done)

    def close(self):
        self.env.close()
