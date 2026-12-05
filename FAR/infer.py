"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Run one simulator case with video, or predict an action chunk from camera images.
"""


import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from far.config import add_policy_arguments
from far.policy import Policy
from far.rollout import run_case, select_case


def main():
    parser = argparse.ArgumentParser(description='Run one recorded simulator case, or predict actions from RGB images.')
    add_policy_arguments(parser)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", nargs="+", help="LIBERO: agent wrist. RoboTwin: head left right.")
    inputs.add_argument("--simulator", type=Path, help="Installed LIBERO or adapted RoboTwin repository.")
    parser.add_argument("--task", required=True,
                        help="Task name or zero-based case-order index, matching L1FT (LIBERO: 0–39; RoboTwin: 0–49).")
    parser.add_argument("--output", help="Video/result directory for a simulator case; .npy file for --images.")
    parser.add_argument("--episode", type=int, default=0, help="Zero-based recorded case index within the selected task/domain.")
    parser.add_argument("--domain", choices=("clean", "random"), help="RoboTwin simulator cases only (default: clean).")
    args = parser.parse_args()
    if args.episode < 0:
        parser.error("--episode must be nonnegative.")
    if args.simulator is not None:
        if args.domain and args.benchmark != "RoboTwin2.0":
            parser.error("--domain is only available for RoboTwin2.0.")
        run_case(args)
        return
    if args.domain or args.episode:
        parser.error("--domain and --episode require --simulator.")
    args.output = "actions.npy" if args.output is None else args.output
    try:
        case, _, _ = select_case(args.benchmark, args.task)
    except ValueError as error:
        parser.error(str(error))
    cameras = [np.array(Image.open(path).convert("RGB")) for path in args.images]
    # Public indices follow L1FT; names preserve FAR's learned embedding IDs.
    task = case["instruction"] if args.benchmark == "LIBERO" else case["task"]
    policy = Policy(args.benchmark, args.backbone, args.checkpoint, args.device)
    actions = policy.predict_chunk(cameras, task)
    np.save(args.output, actions)
    print(f"Saved {actions.shape} action chunk to {args.output}")


if __name__ == "__main__":
    main()
