"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Define model dimensions, action horizons, and benchmark paths.
"""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESOURCE_ROOT = Path(__file__).resolve().parent / "_resources"
if RESOURCE_ROOT.is_dir():
    # Installed wheels read bundled resources and keep user artifacts in the workspace.
    ROOT = Path.cwd()
else:
    RESOURCE_ROOT = ROOT
MODELS = ("fastwam", "imagewam", "fasterwam")
BENCHMARKS = ("libero", "robotwin")
CASE_DIRS = {
    "libero": RESOURCE_ROOT / "assets/LIBERO/cases",
    "robotwin": RESOURCE_ROOT / "assets/RoboTwin2.0/cases",
}


@dataclass(frozen=True)
class Settings:
    model: str
    benchmark: str

    def __post_init__(self):
        if self.model not in MODELS or self.benchmark not in BENCHMARKS:
            raise ValueError(f"Unknown setting: {self.model}/{self.benchmark}")

    @property
    def action_dim(self):
        return 7 if self.benchmark == "libero" else 14

    @property
    def state_dim(self):
        return 8 if self.benchmark == "libero" else 14

    @property
    def horizon(self):
        return 16 if self.model == "imagewam" else 32

    @property
    def replan(self):
        return {"fastwam": (10, 24), "imagewam": (12, 16), "fasterwam": (10, 28)}[self.model][
            self.benchmark == "robotwin"
        ]

    @property
    def checkpoint(self):
        benchmark = "LIBERO" if self.benchmark == "libero" else "RoboTwin2.0"
        model = {"fastwam": "FastWAM", "imagewam": "ImageWAM", "fasterwam": "FasterWAM"}[self.model]
        return ROOT / "ckpts" / benchmark / model / "model.pt"

    @property
    def stats(self):
        name = "robotwin" if self.benchmark == "robotwin" else f"libero_{self.model}"
        return RESOURCE_ROOT / "configs/stats" / f"{name}.json"

    @property
    def context_length(self):
        return 512 if self.model == "imagewam" and self.benchmark == "libero" else 128
