"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Run a single recorded evaluation case without changing its rollout protocol.
"""

import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from far.benchmarks import load_benchmark
from far.config import ROOT
from far.policy import Policy
from far.utils import digest, sha256_file, write_json
from far.video import EpisodeVideo, resolve_ffmpeg


def select_case(benchmark, task, episode=0, domain=None, root=ROOT):
    """Resolve a model task ID/name to one unchanged benchmark case."""
    if episode < 0:
        raise ValueError("--episode must be nonnegative.")
    if benchmark not in ("LIBERO", "RoboTwin2.0"):
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if domain is not None and (benchmark != "RoboTwin2.0" or domain not in ("clean", "random")):
        raise ValueError("--domain must be clean or random and requires RoboTwin2.0.")
    root = Path(root).resolve()
    tasks = json.loads((root / "assets" / benchmark / "tasks.json").read_text())
    task = str(task)
    if task.isdecimal():
        names = [name for name, index in tasks.items() if index == int(task)]
        if len(names) != 1:
            raise ValueError(f"Unknown or ambiguous {benchmark} task ID: {task}")
        task = names[0]
    name = "libero" if benchmark == "LIBERO" else "robotwin"
    path = root / "assets" / benchmark / "cases" / f"{name}.json"
    manifest = json.loads(path.read_text())
    if manifest["benchmark"] != name:
        raise ValueError("Case manifest and policy benchmarks differ.")
    selected_domain = (domain or "clean") if benchmark == "RoboTwin2.0" else None
    cases = [case for case in manifest["cases"]
             if (case["instruction"] == task or case["task_name"] == task
                 if benchmark == "LIBERO" else case["task"] == task)
             and (selected_domain is None or case["domain"] == selected_domain)]
    if not cases:
        raise ValueError(f"No recorded {benchmark} cases match task {task!r} and domain {selected_domain!r}.")
    if episode >= len(cases):
        raise ValueError(f"--episode {episode} is out of range; this task/domain has {len(cases)} cases (0–{len(cases) - 1}).")
    orders = {}
    if manifest.get("scene_orders_file"):
        orders = json.loads((path.parent / manifest["scene_orders_file"]).read_text())
    return cases[episode], path, orders


def run_case(args):
    """Reuse prepare/run from evaluation and passively record existing observations."""
    case, manifest_path, orders = select_case(args.benchmark, args.task, args.episode, args.domain)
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
            "format": "far.single_case.v1", "benchmark": args.benchmark, "backbone": args.backbone,
            "case": case, "case_sha256": digest(case), "full_benchmark": False,
            "checkpoint_sha256": sha256_file(checkpoint or policy.config["checkpoint"]),
            "config_sha256": digest(policy.config),
            "statistics_sha256": sha256_file(policy.config["statistics"]),
            "tasks_sha256": sha256_file(policy.config["tasks"]),
            "case_manifest_sha256": sha256_file(manifest_path),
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
