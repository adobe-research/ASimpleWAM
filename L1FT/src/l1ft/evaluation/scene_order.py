"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Restore recorded object ordering for RoboTwin scenes.
"""

import glob
import os
from pathlib import Path


class RecordedModelOrder:
    """Prefer the recorded object order while accepting locally changed assets."""

    def __init__(self, case, orders):
        scene = case.get("scene") or {}
        self.order = orders.get(scene.get("order_id"), {})
        self.original = None

    def __enter__(self):
        if self.order:
            self.original = glob.glob
            glob.glob = self.glob
        return self

    def __exit__(self, *unused):
        if self.original is not None:
            glob.glob = self.original

    def glob(self, pattern, *args, **kwargs):
        values = self.original(pattern, *args, **kwargs)
        parts = Path(os.fsdecode(pattern)).parts
        if not (
            len(parts) >= 4
            and parts[-4:-2] == ("assets", "objects")
            and (parts[-1] == "model_data*.json")
        ):
            return values
        model = parts[-2]
        names = self.order.get(model)
        if not names:
            return values
        positions = {name: index for index, name in enumerate(names)}
        return sorted(
            values,
            key=lambda value: (positions.get(Path(value).name, len(positions)), Path(value).name),
        )
