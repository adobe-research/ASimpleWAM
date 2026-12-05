"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Load evaluation cases and convert simulator observations and actions.
"""

import gzip
import json
import math
from pathlib import Path

import numpy as np


def read_json(path):
    path = Path(path)
    payload = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return json.loads(payload)


def read_cases(path):
    value = read_json(path)
    if value.get("format") != "nowwam-frozen-cases-v1":
        raise ValueError("Unsupported evaluation case format.")
    cases = value["cases"]
    if len({x["case_id"] for x in cases}) != len(cases):
        raise ValueError("Duplicate evaluation cases.")
    return cases


def libero_observation(observation):
    cameras = [
        np.ascontiguousarray(observation[key][::-1, ::-1])
        for key in ("agentview_image", "robot0_eye_in_hand_image")
    ]
    quat = np.asarray(observation["robot0_eef_quat"], dtype=np.float64)
    w = np.clip(quat[3], -1, 1)
    denominator = math.sqrt(1 - w * w)
    rotation = (
        np.zeros(3) if math.isclose(denominator, 0) else quat[:3] * 2 * math.acos(w) / denominator
    )
    state = np.concatenate(
        [observation["robot0_eef_pos"], rotation, observation["robot0_gripper_qpos"]]
    )
    return cameras, state.astype(np.float32)


def libero_action(action):
    value = np.asarray(action, dtype=np.float32).copy()
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError("LIBERO requires seven finite action values.")
    value[-1] = np.sign(1 - 2 * value[-1])
    return value


def robotwin_observation(observation):
    cameras = [
        observation["observation"][key]["rgb"]
        for key in ("head_camera", "left_camera", "right_camera")
    ]
    return cameras, np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
