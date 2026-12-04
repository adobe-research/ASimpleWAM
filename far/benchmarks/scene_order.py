"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Restore and validate recorded object ordering for RoboTwin scenes.
"""


import glob
import hashlib
import os
from pathlib import Path
import re

import numpy as np

class SceneOrder:
    """Restore the original accepted-case model order, independently of SSD enumeration."""
    def __init__(self, case, orders):
        self.case, self.scene = case, case.get("scene")
        self.order = orders[self.scene["order_id"]] if self.scene else None
        self.original, self.events = None, []

    def __enter__(self):
        if self.order is not None:
            self.original = glob.glob
            glob.glob = self.glob
        return self

    def __exit__(self, *unused):
        if self.original is not None:
            glob.glob = self.original

    def glob(self, pattern, *args, **kwargs):
        values = self.original(pattern, *args, **kwargs)
        parts = Path(os.fsdecode(pattern)).parts
        if not (len(parts) >= 4 and parts[-4:-2] == ("assets", "objects") and parts[-1] == "model_data*.json"):
            return values
        model = parts[-2]
        names = self.order[model]
        found = {Path(v).name: v for v in values}
        if len(found) != len(values) or set(found) != set(names):
            raise ValueError("Scene model candidates differ from the accepted population.")
        ids = [
            int(match[1]) for name in names
            if (match := re.fullmatch(r"model_data(\d+)\.json", name))
        ]
        rng, state = np.random.RandomState(), np.random.get_state()
        rng.set_state(state)
        selected = int(rng.choice(len(ids)))
        self.events.append({
            "model": model, "candidate_ids": ids, "choice_index": selected, "selected_model_id": ids[selected],
            "rng_state_sha256": hashlib.sha256(
                state[1].tobytes() + repr((state[0], *state[2:])).encode()
            ).hexdigest(),
        })
        return [found[name] for name in names]

    def validate(self, env):
        if self.scene is None:
            return None
        fields = (
            "selected_modelname", "selected_model_id", "selected_modelname_A", "selected_model_id_A",
            "selected_modelname_B", "selected_model_id_B", "scale_id",
        )
        actual = {
            name: value.item() if hasattr(value, "item") else value
            for name in fields if (value := getattr(env, name, None)) is not None
        }
        expected = self.scene["model_choices"]
        if actual != self.scene["selected_attributes"] or not expected or not self.events:
            raise ValueError("RoboTwin scene differs from its independent pre-policy observation.")
        # RNG hashes are provenance only; compare the actual object choices.
        def choices(event):
            return {key: value for key, value in event.items() if key != "rng_state_sha256"}
        if len(self.events) % len(expected) or any(
            choices(event) != choices(expected[i % len(expected)]) for i, event in enumerate(self.events)
        ):
            raise ValueError("Scene model choices changed.")
        return {"attributes": actual, "model_choices": self.events, "order_id": self.scene["order_id"]}

