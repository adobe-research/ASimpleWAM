"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Install the recorded RoboTwin preparation fixes.
"""


import json
from datetime import datetime, timezone
from pathlib import Path

from ...utils import sha256_file


def utc():
    return datetime.now(timezone.utc).isoformat()


def install(adapter, simulator):
    if getattr(adapter, "_compat_installed", False):
        return
    from . import bottles, clutter
    for name, module in (("bottles", bottles), ("clutter", clutter)):
        path = Path(__file__).with_name(name + ".json")
        module.install(adapter, simulator, json.loads(path.read_text()), sha256_file(path))
    adapter._compat_installed = True
