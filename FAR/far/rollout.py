"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Run a single recorded evaluation case without changing its rollout protocol.
"""

import os
from pathlib import Path
import random

import numpy as np
import torch

from far.benchmarks import load_benchmark
from far.config import ROOT
from far.policy import Policy
from far.resources import read_cases
from far.utils import write_json
from far.video import EpisodeVideo, resolve_ffmpeg


def select_case(benchmark, task, episode=0, domain=None, root=ROOT):
    """Select a case using L1FT's task names and zero-based case-order indices."""
    if episode < 0:
        raise ValueError("--episode must be nonnegative.")
    if benchmark not in ("LIBERO", "RoboTwin2.0"):
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if domain is not None and (benchmark != "RoboTwin2.0" or domain not in ("clean", "random")):
        raise ValueError("--domain must be clean or random and requires RoboTwin2.0.")
    manifest, path, orders = read_cases(benchmark, root=root)
    cases = manifest["cases"]
    if benchmark == "RoboTwin2.0":
        cases = [case for case in cases if case["domain"] == (domain or "clean")]
    key = "task_name" if benchmark == "LIBERO" else "task"
    names = list(dict.fromkeys(case[key] for case in cases))
    task = str(task)
    if task.isdecimal():
        index = int(task)
        if index >= len(names):
            raise ValueError(f"--task must be a name or an index from 0 to {len(names) - 1}.")
        task = names[index]
    selected = [case for case in cases if case[key] == task]
    if not selected:
        raise ValueError(f"No recorded {benchmark} task matches {task!r}.")
    if episode >= len(selected):
        raise ValueError(f"--episode must be between 0 and {len(selected) - 1} for this task.")
    return selected[episode], path, orders


def run_case(args):
    """Reuse prepare/run from evaluation and passively record existing observations."""
    case, _, orders = select_case(args.benchmark, args.task, args.episode, args.domain)
    simulator_path = Path(args.simulator).resolve()
    if not simulator_path.is_dir():
        raise ValueError(f"Simulator directory does not exist: {simulator_path}")
    output = Path(args.output or "outputs/inference").resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    ffmpeg = resolve_ffmpeg()
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint is not None else None
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".inference.lock"
    # An exclusive marker also prevents two processes from recording to one directory.
    with lock.open("x"):
        pass
    simulator = None
    previous_directory = Path.cwd()
    try:
        # Keep the exact evaluation initialization order and fixed case inputs.
        torch.set_num_threads(1)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        policy = Policy(args.benchmark, args.backbone, checkpoint, args.device)
        if case["replan_steps"] != policy.replan_steps:
            raise ValueError("The policy's replanning interval differs from the selected case.")
        record = {
            "format": "far.single_case.v2", "benchmark": args.benchmark, "backbone": args.backbone,
            "case": case, "full_benchmark": False,
        }
        simulator = load_benchmark(args.benchmark, simulator_path, output, orders)
        simulator.prepare(case, output / "episode")
        with EpisodeVideo(simulator, args.benchmark, output / "video.mp4", ffmpeg=ffmpeg) as recording:
            result = simulator.run(policy, case)
        record.update(result)
        record.update(video="video.mp4", recording=recording.metadata)
        write_json(output / "result.json", record)
        print(f"{case['case_id']}: {'success' if result['success'] else 'failure'} ({result['steps']} steps)")
        print(f"Video: {output / 'video.mp4'}")
        print(f"Result: {output / 'result.json'}")
        return record
    finally:
        try:
            if simulator is not None:
                simulator.close()
        finally:
            os.chdir(previous_directory)
            lock.unlink(missing_ok=True)
