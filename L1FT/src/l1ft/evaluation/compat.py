"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Load the shared RoboTwin expert preparation guard.
"""

import runpy

from ..config import RESOURCE_ROOT


expert_preparation = runpy.run_path(
    str(RESOURCE_ROOT / "assets/RoboTwin2.0/compat/bottles.py")
)["expert_preparation"]
