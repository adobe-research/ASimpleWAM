"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Evaluate frozen cases with one fresh simulator process per episode.
"""

import argparse
from collections import Counter, deque
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

from .cli import add_policy_arguments
from .config import CASE_DIRS, Settings
from .evaluation.common import read_cases


def _case_group(case):
    return case.get("suite", case.get("domain"))


def _make_environment(settings, case, simulator, output):
    if settings.benchmark == "libero":
        from .evaluation.libero import Environment

        return Environment(simulator, case, output)

    from .evaluation.robotwin import Environment

    orders = CASE_DIRS["robotwin"] / "robotwin_full_scene_orders.json.gz"
    return Environment(simulator, case, output, orders)


def _run_episode(connection, environment, case, replan, video=None):
    """Request a new chunk only after its executed prefix has been consumed."""
    actions = deque()
    success = False
    while environment.steps < case["step_limit"]:
        if not actions:
            cameras, state = environment.observation()
            if video is not None and environment.steps == 0:
                video.capture()
            connection.send(("predict", cameras, state, case["instruction"]))
            prediction = connection.recv()
            actions.extend(prediction[:replan])
        success = environment.step(actions.popleft())
        if video is not None:
            video.capture()
        if success:
            break
    return {
        "case_id": case["case_id"],
        "success": success,
        "steps": environment.steps,
        "group": _case_group(case),
    }


def simulator_worker(connection, settings, case, simulator, output, video=None, ffmpeg=None):
    """Own simulator setup, rollout, and cleanup inside one spawned process."""
    environment = None
    terminal_sent = False
    try:
        environment = _make_environment(settings, case, simulator, output)
        if video is None:
            result = _run_episode(connection, environment, case, settings.replan)
        else:
            from .video import EpisodeVideo

            with EpisodeVideo(environment, settings.benchmark, video, ffmpeg=ffmpeg) as recording:
                result = _run_episode(connection, environment, case, settings.replan, recording)
            result["recording"] = recording.metadata
        connection.send(("result", result))
        terminal_sent = True
    except Exception:
        connection.send(("error", traceback.format_exc()))
        terminal_sent = True
    finally:
        if video is not None and terminal_sent:
            # Keep the child alive until the parent receives the completed video or error.
            try:
                connection.recv()
            except (EOFError, OSError):
                pass
        if environment is not None:
            environment.close()
        connection.close()


def evaluate_case(
    policy, settings, case, simulator, output, timeout, *, video=None, ffmpeg=None, on_progress=None
):
    """Serve inference in the parent while a child owns the current simulator."""
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    worker_args = (child, settings, case, simulator, output)
    if video is not None:
        worker_args += (video, ffmpeg)
    process = context.Process(target=simulator_worker, args=worker_args)
    started = False
    try:
        process.start()
        started = True
        child.close()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if on_progress is not None:
                on_progress()
            if parent.poll(1):
                message, *payload = parent.recv()
                if video is not None and message != "predict":
                    parent.send(None)
                if message == "predict":
                    parent.send(policy.predict(*payload))
                elif message == "result":
                    return payload[0]
                else:
                    raise RuntimeError(payload[0])
            # A child may exit after sending a result; drain queued messages first.
            if not process.is_alive() and not parent.poll(0):
                raise RuntimeError(f"Simulator exited with code {process.exitcode}.")
        raise TimeoutError(f"Episode exceeded {timeout} seconds.")
    finally:
        child.close()
        parent.close()
        if started:
            for action in (None, "terminate", "kill"):
                try:
                    if action is not None:
                        getattr(process, action)()
                    process.join(timeout=5)
                except OSError:
                    # A child may exit between checking its state and signalling it.
                    pass
                if not process.is_alive():
                    break


def summarize(results):
    """Average group success rates equally, including for filtered case sets."""
    groups = sorted({result["group"] for result in results})
    values = {
        group: {
            "episodes": sum(result["group"] == group for result in results),
            "successes": sum(result["success"] for result in results if result["group"] == group),
        }
        for group in groups
    }
    for value in values.values():
        value["success_rate_percent"] = 100 * value["successes"] / value["episodes"]
    return {
        "episodes": len(results),
        "groups": values,
        "mean_success_rate_percent": sum(value["success_rate_percent"] for value in values.values())
        / len(values),
    }


def _argument_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate frozen cases with one fresh simulator process per episode."
    )
    add_policy_arguments(parser)
    parser.add_argument("--sim-root", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--suite", help="LIBERO suite, for example libero_spatial.")
    parser.add_argument("--task", help="RoboTwin task name.")
    parser.add_argument("--domain", choices=("clean", "random"))
    parser.add_argument("--limit", type=int, help="Evaluate only the first N selected cases.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=float("inf"),
        help="Optional wall-clock watchdog in seconds; unlimited by default.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record setup failures separately and continue; incomplete runs exit nonzero.",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--list", action="store_true", help="List selected case counts without loading a model."
    )
    return parser


def _select_cases(parser, args):
    cases = read_cases(
        args.cases or CASE_DIRS[args.benchmark] / (args.benchmark + "_cases.json.gz")
    )
    total = len(cases)
    cases = [
        case
        for case in cases
        if (not args.suite or case.get("suite") == args.suite)
        and (not args.task or case.get("task") == args.task)
        and (not args.domain or case.get("domain") == args.domain)
    ]
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive.")
        cases = cases[: args.limit]
    if not cases:
        parser.error("No cases match the selected filters.")
    return cases, total


def _evaluate_cases(policy, settings, cases, args, stream, *, on_case=None, on_progress=None):
    results = []
    infrastructure_errors = []
    case_options = {"on_progress": on_progress} if on_progress is not None else {}
    for case in cases:
        try:
            result = evaluate_case(
                policy,
                settings,
                case,
                args.sim_root.resolve(),
                args.output / case["case_id"],
                args.timeout,
                **case_options,
            )
        except Exception:
            detail = traceback.format_exc()
            (args.output / "error.txt").write_text(detail)
            if not args.continue_on_error:
                raise
            error_dir = args.output / "infrastructure_errors"
            error_dir.mkdir(exist_ok=True)
            (error_dir / (case["case_id"] + ".txt")).write_text(detail)
            infrastructure_errors.append(case["case_id"])
            print(f"INFRASTRUCTURE_ERROR {case['case_id']}", flush=True)
            continue
        results.append(result)
        stream.write(json.dumps(result) + "\n")
        stream.flush()
        print(
            f"{len(results)}/{len(cases)} {result['case_id']} success={result['success']}",
            flush=True,
        )
        if on_case is not None:
            on_case()
    return results, infrastructure_errors


def main():
    parser = _argument_parser()
    args = parser.parse_args()
    if not args.timeout > 0:
        parser.error("--timeout must be positive.")
    settings = Settings(args.model, args.benchmark)
    cases, total = _select_cases(parser, args)
    if args.list:
        print(
            json.dumps(
                {
                    "episodes": len(cases),
                    "groups": dict(Counter(_case_group(case) for case in cases)),
                },
                indent=2,
            )
        )
        return
    if args.sim_root is None or not args.sim_root.is_dir():
        parser.error("Pass an installed benchmark repository with --sim-root.")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "episodes.jsonl"
    # Refuse to overwrite or mix results from separate evaluations.
    with result_path.open("x") as stream:
        from .policy import Policy

        policy = Policy(
            args.model, args.benchmark, args.checkpoint, device=args.device, assets=args.assets
        )
        results, infrastructure_errors = _evaluate_cases(policy, settings, cases, args, stream)
    summary = dict(
        summarize(results)
        if results
        else {"episodes": 0, "groups": {}, "mean_success_rate_percent": None},
        model=args.model,
        benchmark=args.benchmark,
        selected_cases=len(cases),
        complete=len(results) == len(cases),
        infrastructure_errors=infrastructure_errors,
        full_population=not args.cases and len(cases) == total and len(results) == len(cases),
        checkpoint=str(args.checkpoint or settings.checkpoint),
    )
    if infrastructure_errors:
        # A partial run must never be reported as a benchmark score.
        summary["mean_success_rate_percent"] = None
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if infrastructure_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
