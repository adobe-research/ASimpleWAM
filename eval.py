"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Evaluate FAR policies on the recorded LIBERO and RoboTwin cases.
"""


import argparse
from collections import defaultdict
from hashlib import sha256
import json
import random
from pathlib import Path

import numpy as np
import torch

from far.benchmarks import load_benchmark
from far.config import ROOT, add_policy_arguments
from far.policy import Policy
from far.utils import digest, sha256_file, write_json


def evaluate_episode(simulator, policy, case, output):
    """Reuse a completed case or save one newly completed rollout."""
    path = output / "episodes" / f"{case['case_id']}.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result["case_sha256"] != digest(case):
            raise ValueError("A saved episode belongs to different case inputs.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        simulator.prepare(case, path.parent / case["case_id"])
        result = {"case_id": case["case_id"], "case_sha256": digest(case), **simulator.run(policy, case)}
        write_json(path, result)
    return result


def success_summary(values):
    return {"successes": sum(values), "episodes": len(values),
            "success_rate": sum(values) / len(values)}


def main():
    parser = argparse.ArgumentParser(description='Evaluate one FAR policy on the recorded LIBERO or RoboTwin cases.' if __doc__ is not None else None)
    add_policy_arguments(parser)
    parser.add_argument("--simulator", type=Path, required=True, help="Installed LIBERO or RoboTwin repository.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, help="Override the recorded case manifest.")
    parser.add_argument("--task", help="Evaluate one task name.")
    parser.add_argument("--domain", choices=("clean", "random"), help="RoboTwin only.")
    parser.add_argument("--limit", type=int, help="Small smoke run; not a complete benchmark score.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    args.output, args.simulator = args.output.resolve(), args.simulator.resolve()
    name = "libero" if args.benchmark == "LIBERO" else "robotwin"
    manifest_path = (args.cases or ROOT / "assets" / args.benchmark / "cases" / f"{name}.json").resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest["benchmark"] != name:
        parser.error("Case manifest and policy benchmarks differ.")
    orders = {}
    scene_orders_sha256 = None
    if manifest.get("scene_orders_file"):
        order_path = manifest_path.parent / manifest["scene_orders_file"]
        order_bytes = order_path.read_bytes()
        orders = json.loads(order_bytes)
        scene_orders_sha256 = sha256(order_bytes).hexdigest()
    cases = [case for case in manifest["cases"]
             if (not args.task or case.get("task", case.get("task_name")) == args.task)
             and (not args.domain or case.get("domain") == args.domain)]
    cases = cases[:args.limit] if args.limit else cases
    if not cases:
        parser.error("No evaluation cases matched.")
    torch.set_num_threads(1)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    policy = Policy(args.benchmark, args.backbone, args.checkpoint, args.device)
    if any(case["replan_steps"] != policy.replan_steps for case in cases):
        raise ValueError("The policy's replanning interval differs from the selected cases.")
    run = {"benchmark": args.benchmark, "backbone": args.backbone,
           "checkpoint_sha256": sha256_file(args.checkpoint or policy.config["checkpoint"]),
           "config_sha256": digest(policy.config),
           "statistics_sha256": sha256_file(policy.config["statistics"]),
           "tasks_sha256": sha256_file(policy.config["tasks"]),
           "case_manifest_sha256": sha256_file(manifest_path), "selected_cases_sha256": digest(cases),
           "full_benchmark": args.cases is None and len(cases) == len(manifest["cases"])}
    if scene_orders_sha256 is not None:
        run["scene_orders_sha256"] = scene_orders_sha256
    run_path = args.output / "run.json"
    if run_path.exists():
        saved_run = json.loads(run_path.read_text())
        if saved_run.get("scene_orders_sha256") != scene_orders_sha256:
            raise ValueError("The output directory uses different or unverified scene order data. Use a new output directory.")
        if saved_run != run:
            raise ValueError("The output directory belongs to a different evaluation selection or checkpoint.")
    elif any((args.output / "episodes" / f"{case['case_id']}.json").exists() for case in cases):
        raise ValueError("Saved episodes have no run provenance. Use a new output directory.")
    write_json(run_path, run)
    simulator = load_benchmark(args.benchmark, args.simulator, args.output, orders)
    groups = defaultdict(list)
    try:
        for case in cases:
            result = evaluate_episode(simulator, policy, case, args.output)
            group = case.get("suite", case.get("domain"))
            groups[group].append(result["success"])
            print(f"{case['case_id']}: {'success' if result['success'] else 'failure'}", flush=True)
    finally:
        simulator.close()
    summary = {group: success_summary(values) for group, values in groups.items()}
    all_results = [value for values in groups.values() for value in values]
    summary["overall"] = {**success_summary(all_results), "full_benchmark": run["full_benchmark"]}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
