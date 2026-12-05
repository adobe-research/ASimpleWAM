"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Read shared benchmark cases while retaining FAR's task IDs and rollout settings.
"""

import gzip
import json
from pathlib import Path

from .config import ROOT, resource_root

_NAMES = {"LIBERO": "libero", "RoboTwin2.0": "robotwin"}
_REPLAN = {"LIBERO": 10, "RoboTwin2.0": 24}


def _read_json(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def read_cases(benchmark, *, root=ROOT, path=None):
    """Return a manifest, its resolved path, and its scene orders.

    Default shared cases use FAR's replanning interval. Explicit custom manifests
    retain their own case fields and replanning values for the caller to validate.
    """
    if benchmark not in _NAMES:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    case_path = (
        resource_root(root) / "assets" / benchmark / "cases" / f"{_NAMES[benchmark]}_cases.json.gz"
        if path is None else Path(path)
    ).resolve()
    manifest = _read_json(case_path)
    if not isinstance(manifest, dict) or manifest.get("benchmark") != _NAMES[benchmark]:
        raise ValueError("Case manifest and policy benchmarks differ.")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
        raise ValueError("A case manifest must contain a list of case dictionaries.")
    if path is None:
        manifest = dict(manifest, cases=[dict(case, replan_steps=_REPLAN[benchmark]) for case in cases])
    orders = {}
    if manifest.get("scene_orders_file"):
        order_path = case_path.parent / manifest["scene_orders_file"]
        compressed = Path(str(order_path) + ".gz")
        if not order_path.is_file() and compressed.is_file():
            order_path = compressed
        orders = _read_json(order_path)
    return manifest, case_path, orders


def read_tasks(case_path):
    """Derive checkpoint/training IDs; public inference indices use case order."""
    manifest = _read_json(case_path)
    fields = {"libero": "instruction", "robotwin": "task"}
    if not isinstance(manifest, dict) or manifest.get("benchmark") not in fields:
        raise ValueError("Unknown task-map benchmark.")
    field = fields[manifest["benchmark"]]
    cases = manifest.get("cases")
    if not isinstance(cases, list) or any(
        not isinstance(case, dict) or not isinstance(case.get(field), str) for case in cases
    ):
        raise ValueError("A case manifest must contain named benchmark tasks.")
    names = sorted({case[field] for case in cases})
    return {name: index for index, name in enumerate(names)}
