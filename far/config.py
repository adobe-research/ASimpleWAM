"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Resolve FAR configuration paths and shared command line arguments.
"""


import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKBONES = ("I-JEPA-H", "V-JEPA2-H", "DINOv3-H", "DINOv3-7B",
             "Wan2.2I2V", "MiniMaxH3FL2VA", "FLUX2Klein")
BENCHMARKS = ("LIBERO", "RoboTwin2.0")


def load_config(benchmark, backbone, root=ROOT):
    root = Path(root).resolve()
    config = json.loads((root / "configs" / benchmark / f"{backbone}.json").read_text())
    for key in ("checkpoint", "encoder_path", "maps_directory", "statistics", "tasks"):
        config[key] = str(root / config[key])
    return config


def add_policy_arguments(parser):
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Override the released action-head weights.")
    parser.add_argument("--device", default="cuda")
