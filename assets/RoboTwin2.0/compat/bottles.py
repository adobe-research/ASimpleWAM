"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Handle failed bottle task expert plans before FAR or L1FT policy evaluation.
"""


import ast
import copy
from contextlib import contextmanager
import functools
import importlib
from pathlib import Path

def guarded_function(original, source, failed_plan):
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
                    f"if _failed_expert_exit(self, {variable}):\n    break"
                ).body[0]
                ast.copy_location(guard, node)
                return [node, guard]
            return node

    function = InsertFailedPlanExit().visit(function)
    if sorted(sites) != ["left_action", "right_action"]:
        raise ValueError("The native task no longer has the two registered unsafe action accesses.")
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = dict(original.__globals__)
    namespace["_failed_expert_exit"] = failed_plan
    exec(compile(module, str(source) + " [registered expert initialization guard]", "exec"), namespace)
    guarded = functools.wraps(original)(namespace["play_once"])
    return guarded


@contextmanager
def expert_preparation(task, root):
    """Guard the recorded task only during preparation, then restore its method."""
    if task != "put_bottles_dustbin":
        yield
        return
    source = Path(root) / "envs/put_bottles_dustbin.py"
    cls = getattr(importlib.import_module("envs.put_bottles_dustbin"), "put_bottles_dustbin")
    original_play = cls.play_once
    if Path(original_play.__code__.co_filename).resolve() != source.resolve():
        raise ValueError("Another runtime modification already replaced the native expert method.")

    def failed_plan(env, action):
        if env.plan_success:
            return False
        if not (
            isinstance(action, tuple) and len(action) == 2 and action[0] is None
            and isinstance(action[1], list) and not action[1]
        ):
            return False
        if not env.need_plan:
            raise ValueError("The failed-plan exit must apply only to the native expert replay.")
        return True

    cls.play_once = guarded_function(original_play, source, failed_plan)
    try:
        yield
    finally:
        cls.play_once = original_play


def install(RobotwinAdapter, root):
    """Keep FAR's existing prepare wrapper and close order."""
    original_prepare = RobotwinAdapter.prepare

    @functools.wraps(original_prepare)
    def prepare(adapter, case, directory):
        if case["task"] != "put_bottles_dustbin":
            return original_prepare(adapter, case, directory)
        adapter.close()
        with expert_preparation(case["task"], root):
            return original_prepare(adapter, case, directory)

    RobotwinAdapter.prepare = prepare
    return original_prepare
