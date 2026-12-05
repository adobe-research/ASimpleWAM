"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Install the recorded RoboTwin preparation fixes.
"""


def install(adapter, simulator):
    if getattr(adapter, "_compat_installed", False):
        return
    from . import bottles, clutter
    for module in (bottles, clutter):
        module.install(adapter, simulator)
    adapter._compat_installed = True
