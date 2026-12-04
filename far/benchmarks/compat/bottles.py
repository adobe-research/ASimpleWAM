"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Handle failed bottle task expert plans before policy evaluation.
"""


import ast
import copy
import functools
import importlib
from pathlib import Path

from ...utils import digest, sha256_file, write_json
from . import utc


def guarded_function(original, source, record_failure):
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "put_bottles_dustbin")
    function = copy.deepcopy(next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "play_once"
    ))
    sites = []

    class InsertFailedPlanExit(ast.NodeTransformer):
        def visit_Assign(self, node):
            self.generic_visit(node)
            if (
                len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("left_action", "right_action")
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "grasp_actor"
            ):
                variable = node.targets[0].id
                sites.append(variable)
                guard = ast.parse(
                    f"if _registered_failed_expert_exit(self, {variable}, {variable!r}):\n    break"
                ).body[0]
                ast.copy_location(guard, node)
                return [node, guard]
            return node

    function = InsertFailedPlanExit().visit(function)
    if sorted(sites) != ["left_action", "right_action"]:
        raise ValueError("The native task no longer has the two registered unsafe action accesses.")
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = dict(original.__globals__)
    namespace["_registered_failed_expert_exit"] = record_failure
    exec(compile(module, str(source) + " [registered expert initialization guard]", "exec"), namespace)
    guarded = functools.wraps(original)(namespace["play_once"])
    return guarded, ast.dump(module, include_attributes=False)


def install(RobotwinAdapter, root, registration, registration_sha256):
    original_prepare = RobotwinAdapter.prepare
    source = root / "envs/put_bottles_dustbin.py"

    @functools.wraps(original_prepare)
    def prepare(adapter, case, directory):
        if case["task"] != "put_bottles_dustbin":
            return original_prepare(adapter, case, directory)
        adapter.close()
        cls = getattr(importlib.import_module("envs.put_bottles_dustbin"), "put_bottles_dustbin")
        original_play = cls.play_once
        if Path(original_play.__code__.co_filename).resolve() != source.resolve():
            raise ValueError("Another runtime modification already replaced the native expert method.")
        events = []

        def record_failure(env, action, site):
            if env.plan_success:
                return False
            if not (
                isinstance(action, tuple) and len(action) == 2 and action[0] is None
                and isinstance(action[1], list) and not action[1]
            ):
                return False
            if not env.need_plan:
                raise ValueError("The failed-plan exit must apply only to the native expert replay.")
            events.append({
                "at": utc(), "case_id": case["case_id"], "case_sha256": digest(case),
                "seed": case["seed"], "site": site, "plan_success": False,
                "native_action_sentinel": [None, []],
                "handling": "Exit the native bottle loop and execute its unchanged final information bookkeeping.",
                "phase": "expert_replay_before_native_scene_reset",
            })
            write_json(Path(directory) / "expert_initialization_recovery.json", {
                "registration_sha256": registration_sha256, "events": events,
                "policy_actions": 0, "seed_changed": False, "fabricated_actions": 0,
            })
            return True

        guarded, representation = guarded_function(original_play, source, record_failure)
        cls.play_once = guarded
        try:
            receipt = original_prepare(adapter, case, directory)
        finally:
            cls.play_once = original_play
        receipt["expert_initialization_recovery"] = {
            "registration_sha256": registration_sha256, "events": events,
            "guarded_expert_ast_sha256": digest(representation),
            "native_source_sha256": sha256_file(source),
            "method_restored_before_policy": cls.play_once is original_play,
            "source_files_modified": False, "expert_control_flow_guarded": True,
            "policy_actions": 0, "fabricated_actions": 0, "seed_changed": False,
            "scene_reset": "The unchanged native adapter reset the same fixed seed before returning this receipt.",
        }
        write_json(Path(directory) / "initialization.json", receipt)
        return receipt

    RobotwinAdapter.prepare = prepare
    return original_prepare
