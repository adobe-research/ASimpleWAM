"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Isolate mutable clutter defaults between RoboTwin evaluation cases.
"""


import ast
import copy
import functools
import importlib
from pathlib import Path

def native_defaults(source):
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(item for item in tree.body
               if isinstance(item, ast.ClassDef) and item.name == "Base_Task")
    method = next(item for item in cls.body
                  if isinstance(item, ast.FunctionDef) and item.name == "get_cluttered_table")
    return tuple(ast.literal_eval(value) for value in method.args.defaults)


def isolated_prepare(delegate, native, pristine):
    @functools.wraps(delegate)
    def prepare(adapter, case, directory):
        if case["domain"] != "random":
            return delegate(adapter, case, directory)
        prior = native.__defaults__
        native.__defaults__ = copy.deepcopy(pristine)
        try:
            return delegate(adapter, case, directory)
        finally:
            native.__defaults__ = prior
    return prepare


def install(RobotwinAdapter, root):
    source = root / "envs/_base_task.py"
    base = importlib.import_module("envs._base_task").Base_Task
    native = base.get_cluttered_table
    pristine = native_defaults(source)
    if (
        Path(native.__code__.co_filename).resolve() != source.resolve()
        or native.__defaults__ != pristine
    ):
        raise ValueError("Install case isolation only before the fresh worker prepares any native case.")
    original = RobotwinAdapter.prepare
    RobotwinAdapter.prepare = isolated_prepare(original, native, pristine)
    return original
