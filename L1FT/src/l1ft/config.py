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
_BUNDLED_RESOURCES = Path(__file__).resolve().parent / "_resources"
_RESOURCE_FILES = (
    "configs/stats/libero.json",
    "configs/stats/robotwin.json",
    "configs/training/libero.json",
    "configs/training/robotwin.json",
    "assets/LIBERO/cases/libero_cases.json.gz",
    "assets/RoboTwin2.0/cases/robotwin_cases.json.gz",
    "assets/RoboTwin2.0/cases/robotwin_full_scene_orders.json.gz",
    "assets/RoboTwin2.0/compat/bottles.py",
    "assets/RoboTwin2.0/compat/simulator_files.json",
)


def _find_resource_root():
    # Wheels bundle resources; checkouts share the repository root. Source
    # distributions stage the same files beside setup.py so they stand alone.
    candidates = (_BUNDLED_RESOURCES,) if _BUNDLED_RESOURCES.is_dir() else (ROOT.parent, ROOT)
    missing_by_root = []
    for candidate in candidates:
        missing = [name for name in _RESOURCE_FILES if not (candidate / name).is_file()]
        if not missing:
            return candidate
        missing_by_root.append(f"{candidate}: {', '.join(missing)}")
    raise FileNotFoundError(
        "L1FT benchmark resources are missing. Use the complete repository or an installed "
        "L1FT distribution. Missing files by location: " + "; ".join(missing_by_root)
    )


RESOURCE_ROOT = _find_resource_root()
if RESOURCE_ROOT == _BUNDLED_RESOURCES:
    # Keep installed-wheel checkpoints and downloads in the user's workspace.
    ROOT = Path.cwd()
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
        return RESOURCE_ROOT / "configs/stats" / f"{self.benchmark}.json"

    @property
    def context_length(self):
        return 512 if self.model == "imagewam" and self.benchmark == "libero" else 128
