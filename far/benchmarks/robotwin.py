"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Run FAR evaluation episodes with fixed RoboTwin scenes.
"""


import importlib
import os
from pathlib import Path
import sys

import numpy as np
import yaml

from .scene_order import SceneOrder


class RoboTwin:
    def __init__(self, simulator, output, orders):
        self.root = Path(simulator).resolve()
        self.orders = orders
        sys.path[:0] = [str(self.root), str(self.root / "description/utils")]
        os.chdir(self.root)
        self.descriptions = importlib.import_module("generate_episode_instructions").generate_episode_descriptions
        self.env = None
        # These two archived fixes affect expert scene preparation only.
        from .compat import install
        install(type(self), self.root)

    def arguments(self, case):
        directory = self.root / "task_config"
        def read(name):
            return yaml.safe_load((directory / name).read_text())
        args = read(case["task_config"] + ".yml")
        embodiments, cameras = read("_embodiment_config.yml"), read("_camera_config.yml")
        if args["embodiment"] != ["aloha-agilex"]:
            raise ValueError("The released policies use the Aloha AgileX embodiment.")
        robot = embodiments["aloha-agilex"]["file_path"]
        robot_config = yaml.safe_load((self.root / robot / "config.yml").read_text())
        camera = cameras[args["camera"]["head_camera_type"]]
        args.update(task_name=case["task"], task_config=case["task_config"], eval_mode=True,
                    policy_name="far", ckpt_setting="ema", render_freq=0,
                    left_robot_file=robot, right_robot_file=robot, dual_arm_embodied=True,
                    left_embodiment_config=robot_config, right_embodiment_config=robot_config,
                    head_camera_h=camera["h"], head_camera_w=camera["w"])
        args.pop("eval_video_save_dir", None)
        return args

    def prepare(self, case, directory):
        self.close()
        cls = getattr(importlib.import_module("envs." + case["task"]), case["task"])
        self.env = cls()
        args = self.arguments(case)
        for attempt in range(5):
            with SceneOrder(case, self.orders) as order:
                try:
                    self.env.setup_demo(now_ep_num=case["standard_episode_index"], seed=case["seed"],
                                        is_test=True, **args)
                    info = self.env.play_once()
                    self.env.close_env()
                    self.env.setup_demo(now_ep_num=case["standard_episode_index"], seed=case["seed"],
                                        is_test=True, **args)
                except Exception as error:
                    self.env.close_env()
                    if attempt == 4 or any(x in str(error).lower() for x in ("out of memory", "cuda error")):
                        raise
                    continue
                order.validate(self.env)
                break
        if self.env.step_lim != case["step_limit"]:
            raise ValueError("RoboTwin's rollout budget differs from the fixed cases.")
        descriptions = self.descriptions(case["task"], [info["info"]], 100)
        np.random.choice(descriptions[0]["unseen"])
        self.env.set_instruction(instruction=case["instruction"])
        return {"seed": case["seed"]}

    def run(self, policy, case):
        policy.reset(case["task"])
        while self.env.take_action_cnt < case["step_limit"]:
            cameras = None
            if not policy.pending:
                observation = self.env.get_obs()["observation"]
                cameras = [observation[key]["rgb"]
                           for key in ("head_camera", "left_camera", "right_camera")]
            self.env.take_action(policy.step(cameras), action_type="qpos")
            if self.env.eval_success:
                return {"success": True, "steps": int(self.env.take_action_cnt)}
        return {"success": False, "steps": int(self.env.take_action_cnt)}

    def close(self):
        if self.env is not None:
            self.env.close_env(clear_cache=True)
        self.env = None
