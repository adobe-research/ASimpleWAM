"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Share model selection across training, inference and evaluation commands.
"""

from pathlib import Path

from .config import BENCHMARKS, MODELS


def add_model_arguments(parser):
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)


def add_policy_arguments(parser):
    add_model_arguments(parser)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--device", default="cuda")
