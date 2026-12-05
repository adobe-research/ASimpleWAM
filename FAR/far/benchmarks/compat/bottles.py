"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Load the shared RoboTwin expert preparation fix.
"""


from pathlib import Path
import runpy

from ...config import RESOURCE_ROOT, ROOT


def _shared_fix():
    for directory in (
        Path(__file__).with_name("_shared"),
        RESOURCE_ROOT / "assets/RoboTwin2.0/compat",
        ROOT / "assets/RoboTwin2.0/compat",
    ):
        source = directory / "bottles.py"
        if source.is_file():
            return runpy.run_path(str(source))
    raise FileNotFoundError("The shared RoboTwin bottles fix is missing; reinstall FAR from the complete repository.")


install = _shared_fix()["install"]
