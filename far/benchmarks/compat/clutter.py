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

from ...utils import digest, write_json
from . import utc


def native_defaults(source):
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(item for item in tree.body
               if isinstance(item, ast.ClassDef) and item.name == "Base_Task")
    method = next(item for item in cls.body
                  if isinstance(item, ast.FunctionDef) and item.name == "get_cluttered_table")
    return tuple(ast.literal_eval(value) for value in method.args.defaults)


def isolated_prepare(delegate, native, pristine, registration_sha256):
    @functools.wraps(delegate)
    def prepare(adapter, case, directory):
        if case["domain"] != "random":
            return delegate(adapter, case, directory)
        prior = native.__defaults__
        entry = copy.deepcopy(prior)
        working = copy.deepcopy(pristine)
        native.__defaults__ = working
        error = None
        try:
            receipt = delegate(adapter, case, directory)
        except Exception as failure:
            error = {"type": type(failure).__name__, "message": str(failure)}
            raise
        finally:
            after = copy.deepcopy(native.__defaults__)
            native.__defaults__ = prior
            evidence = {
                "at": utc(), "registration_sha256": registration_sha256,
                "case_id": case["case_id"], "case_sha256": digest(case), "seed": case["seed"],
                "process_defaults_at_entry": entry, "fresh_native_case_defaults": pristine,
                "defaults_after_native_preparation": after,
                "original_default_objects_restored": native.__defaults__ is prior,
                "native_preparation_error": error, "policy_actions": 0,
                "seed_changed": False, "source_files_modified": False,
                "native_method_body_changed": False, "internal_setup_retries_changed": False,
                "scope": "Start this fixed Random case with the source-literal default bounds. Native expert replay and same-seed reset share their original within-case mutable defaults.",
            }
            write_json(Path(directory) / "clutter_initialization_state.json", evidence)
        receipt["clutter_initialization_state"] = evidence
        write_json(Path(directory) / "initialization.json", receipt)
        return receipt
    return prepare


def install(RobotwinAdapter, root, registration, registration_sha256):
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
    RobotwinAdapter.prepare = isolated_prepare(original, native, pristine, registration_sha256)
    return original
