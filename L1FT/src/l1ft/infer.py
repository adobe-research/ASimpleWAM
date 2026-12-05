"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Run one recorded simulator case and save its complete video.
"""

import argparse
import json
from pathlib import Path
import traceback

from .cli import add_policy_arguments
from .config import CASE_DIRS, Settings
from .evaluate import evaluate_case
from .evaluation.common import read_cases
from .video import resolve_ffmpeg


def select_case(benchmark, task, episode=0, domain=None):
    """Select an unchanged recorded case by task name or zero-based task index."""
    if episode < 0:
        raise ValueError("--episode must be nonnegative.")
    if benchmark not in ("libero", "robotwin"):
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if domain is not None and (benchmark != "robotwin" or domain not in ("clean", "random")):
        raise ValueError("--domain requires RoboTwin and must be clean or random.")
    cases = read_cases(CASE_DIRS[benchmark] / (benchmark + "_cases.json.gz"))
    if benchmark == "robotwin":
        cases = [case for case in cases if case["domain"] == (domain or "clean")]
    key = "task_name" if benchmark == "libero" else "task"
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
    return selected[episode]


def main():
    parser = argparse.ArgumentParser(
        description="Run one recorded case and save its complete video."
    )
    add_policy_arguments(parser)
    parser.add_argument("--sim-root", type=Path, required=True)
    parser.add_argument("--task", required=True, help="Task name or zero-based task index.")
    parser.add_argument(
        "--episode", type=int, default=0, help="Recorded episode index within the task."
    )
    parser.add_argument(
        "--domain", choices=("clean", "random"), help="RoboTwin only; default: clean."
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/inference"))
    parser.add_argument(
        "--timeout",
        type=float,
        default=float("inf"),
        help="Optional episode watchdog in seconds; unlimited by default.",
    )
    args = parser.parse_args()
    try:
        case = select_case(args.benchmark, args.task, args.episode, args.domain)
    except ValueError as error:
        parser.error(str(error))
    if not args.sim_root.is_dir():
        parser.error("Pass an installed benchmark repository with --sim-root.")
    if not args.timeout > 0:
        parser.error("--timeout must be positive.")
    output = args.output.resolve()
    if output.exists():
        parser.error("Use a new output directory for each run.")
    ffmpeg = resolve_ffmpeg()
    output.mkdir(parents=True)
    settings = Settings(args.model, args.benchmark)
    try:
        from .policy import Policy

        policy = Policy(
            args.model, args.benchmark, args.checkpoint, device=args.device, assets=args.assets
        )
        result = evaluate_case(
            policy,
            settings,
            case,
            args.sim_root.resolve(),
            output / "episode",
            args.timeout,
            video=output / "video.mp4",
            ffmpeg=ffmpeg,
        )
        result.update(
            model=args.model,
            benchmark=args.benchmark,
            case=case,
            full_benchmark=False,
            checkpoint=str((args.checkpoint or settings.checkpoint).resolve()),
            replan_steps=settings.replan,
            video="video.mp4",
        )
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    except Exception:
        (output / "error.txt").write_text(traceback.format_exc())
        raise
    print(f"{case['case_id']}: success={result['success']} ({result['steps']} steps)")
    print(f"Video: {output / 'video.mp4'}")
    print(f"Result: {output / 'result.json'}")


if __name__ == "__main__":
    main()
