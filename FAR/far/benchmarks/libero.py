"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Run FAR evaluation episodes in the LIBERO simulator.
"""


import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


class Libero:
    def __init__(self, simulator, output):
        root = Path(simulator).resolve()
        self.root = root / "libero/libero"
        directory = Path(output) / "libero_config"
        directory.mkdir(parents=True, exist_ok=True)
        paths = {"benchmark_root": str(self.root), "bddl_files": str(self.root / "bddl_files"),
                 "init_states": str(self.root / "init_files"), "assets": str(self.root / "assets"),
                 "datasets": str(directory / "unused_datasets")}
        (directory / "config.yaml").write_text(json.dumps(paths))
        os.environ["LIBERO_CONFIG_PATH"] = str(directory.resolve())
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
        sys.path.insert(0, str(root))
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        self.benchmarks, self.environment = benchmark.get_benchmark_dict(), OffScreenRenderEnv
        self.suites, self.env = {}, None

    def prepare(self, case, directory):
        self.close()
        name = case["suite"]
        if name not in self.suites:
            self.suites[name] = self.benchmarks[name](task_order_index=0)
        task = self.suites[name].get_task(case["task_id"])
        if task.name != case["task_name"] or task.language != case["instruction"]:
            raise ValueError("The installed LIBERO tasks differ from the recorded cases.")
        states = self.root / "init_files" / task.problem_folder / task.init_states_file
        self.env = self.environment(
            bddl_file_name=str(self.root / "bddl_files" / task.problem_folder / task.bddl_file),
            camera_heights=case["camera_resolution"], camera_widths=case["camera_resolution"],
            render_gpu_device_id=int(os.environ["MUJOCO_EGL_DEVICE_ID"]),
        )
        self.env.seed(case["seed"])
        self.env.reset()
        # Official benchmark state files contain trusted NumPy records.
        initial = torch.load(states, map_location="cpu", weights_only=False)[case["initial_state_index"]]
        self.observation = self.env.set_init_state(initial)
        for _ in range(case["settle_steps"]):
            self.observation, _, _, _ = self.env.step([0, 0, 0, 0, 0, 0, -1])

    def run(self, policy, case):
        policy.reset(case["instruction"])
        for step in range(1, case["step_limit"] + 1):
            cameras = None
            if not policy.pending:
                cameras = [np.ascontiguousarray(self.observation[key][::-1, ::-1])
                           for key in ("agentview_image", "robot0_eye_in_hand_image")]
            action = policy.step(cameras)
            action[-1] = np.sign(1 - 2 * action[-1])
            self.observation, _, success, _ = self.env.step(action)
            if success:
                return {"success": True, "steps": step}
        return {"success": False, "steps": case["step_limit"]}

    def close(self):
        if self.env is not None:
            self.env.close()
        self.env = None
