"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Evaluate FAR policies on the recorded LIBERO and RoboTwin cases.
"""


import argparse
from collections import defaultdict
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from far.benchmarks import load_benchmark
from far.config import ROOT, add_policy_arguments
from far.policy import Policy
from far.utils import digest, sha256_file, write_json


def evaluate_episode(simulator, policy, case, output, fingerprint):
    """Reuse a completed case or save one newly completed rollout."""
    path = output / "episodes" / f"{case['case_id']}.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result.get("fingerprint") != fingerprint or result.get("case_id") != case["case_id"]:
            raise ValueError("A saved episode belongs to a different run or case. Use a new output directory.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        simulator.prepare(case, path.parent / case["case_id"])
        result = {"case_id": case["case_id"], "fingerprint": fingerprint, **simulator.run(policy, case)}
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
    if manifest.get("scene_orders_file"):
        order_path = manifest_path.parent / manifest["scene_orders_file"]
        orders = json.loads(order_path.read_bytes())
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
    run = {"format": "far.eval.v3", "benchmark": args.benchmark, "backbone": args.backbone,
           "full_benchmark": args.cases is None and len(cases) == len(manifest["cases"])}
    # Case IDs define the fixed test selection; dataset contents are not versioned.
    run["fingerprint"] = digest({
        **run, "checkpoint": sha256_file(args.checkpoint or policy.config["checkpoint"]),
        "config": policy.config, "statistics": sha256_file(policy.config["statistics"]),
        "tasks": sha256_file(policy.config["tasks"]), "cases": [case["case_id"] for case in cases],
    })
    run_path = args.output / "run.json"
    if run_path.exists():
        saved_run = json.loads(run_path.read_text())
        if saved_run.get("format") != "far.eval.v3" or "fingerprint" not in saved_run:
            raise ValueError("Saved evaluation uses a previous result format. Use a new output directory.")
        if saved_run != run:
            raise ValueError("The output directory belongs to different evaluation inputs. Use a new output directory.")
    elif any((args.output / "episodes" / f"{case['case_id']}.json").exists() for case in cases):
        raise ValueError("Saved episodes have no run identity. Use a new output directory.")
    write_json(run_path, run)
    previous_directory = Path.cwd()
    simulator = None
    groups = defaultdict(list)
    try:
        simulator = load_benchmark(args.benchmark, args.simulator, args.output, orders)
        for case in cases:
            result = evaluate_episode(simulator, policy, case, args.output, run["fingerprint"])
            group = case.get("suite", case.get("domain"))
            groups[group].append(result["success"])
            print(f"{case['case_id']}: {'success' if result['success'] else 'failure'}", flush=True)
    finally:
        try:
            if simulator is not None:
                simulator.close()
        finally:
            os.chdir(previous_directory)
    summary = {group: success_summary(values) for group, values in groups.items()}
    all_results = [value for values in groups.values() for value in values]
    summary["overall"] = {**success_summary(all_results), "full_benchmark": run["full_benchmark"]}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
