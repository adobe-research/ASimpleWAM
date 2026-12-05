"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Set up RoboTwin episodes and execute joint actions.
"""

import importlib
import os
from pathlib import Path
import sys

import numpy as np
import yaml

from .common import read_json, robotwin_observation
from .compat import expert_preparation
from .scene_order import RecordedModelOrder


class Environment:
    def __init__(self, root, case, output, scene_orders):
        self.root = Path(root).resolve()
        sys.path[:0] = [str(self.root), str(self.root / "description/utils")]
        os.chdir(self.root)
        configs = self.root / "task_config"
        args = yaml.safe_load((configs / (case["task_config"] + ".yml")).read_text())
        embodiments = yaml.safe_load((configs / "_embodiment_config.yml").read_text())
        cameras = yaml.safe_load((configs / "_camera_config.yml").read_text())
        if args["embodiment"] != ["aloha-agilex"]:
            raise ValueError("These checkpoints use the dual-arm Aloha AgileX embodiment.")
        robot = embodiments["aloha-agilex"]["file_path"]
        robot_config = yaml.safe_load((self.root / robot / "config.yml").read_text())
        args.update(
            task_name=case["task"],
            task_config=case["task_config"],
            eval_mode=True,
            policy_name="l1ft",
            ckpt_setting="release",
            render_freq=0,
            left_robot_file=robot,
            right_robot_file=robot,
            dual_arm_embodied=True,
            left_embodiment_config=robot_config,
            right_embodiment_config=robot_config,
            head_camera_h=cameras[args["camera"]["head_camera_type"]]["h"],
            head_camera_w=cameras[args["camera"]["head_camera_type"]]["w"],
        )
        args.pop("eval_video_save_dir", None)
        self.env = getattr(importlib.import_module("envs." + case["task"]), case["task"])()
        orders = read_json(scene_orders)
        with RecordedModelOrder(case, orders), expert_preparation(case["task"], self.root):
            self.env.setup_demo(
                now_ep_num=case["standard_episode_index"], seed=case["seed"], is_test=True, **args
            )
            info = self.env.play_once()
            self.env.close_env()
            self.env.setup_demo(
                now_ep_num=case["standard_episode_index"], seed=case["seed"], is_test=True, **args
            )
        if int(self.env.step_lim) != case["step_limit"]:
            raise ValueError("RoboTwin step limit differs from the recorded evaluation case.")
        from generate_episode_instructions import generate_episode_descriptions

        descriptions = generate_episode_descriptions(case["task"], [info["info"]], 100)
        np.random.choice(descriptions[0]["unseen"])  # Preserve the native random draw.
        self.env.set_instruction(instruction=case["instruction"])

    @property
    def steps(self):
        return int(self.env.take_action_cnt)

    def observation(self):
        return robotwin_observation(self.env.get_obs())

    def step(self, action):
        value = np.asarray(action, dtype=np.float32)
        if value.shape != (14,) or not np.isfinite(value).all():
            raise ValueError("RoboTwin requires 14 finite absolute joint/gripper actions.")
        self.env.take_action(value, action_type="qpos")
        return bool(self.env.eval_success)

    def close(self):
        self.env.close_env(clear_cache=True)
