#!/usr/bin/env bash
# Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
#
# This file constitutes Licensed Materials under the Adobe Research License.
# Use is limited to noncommercial research purposes.
# See the LICENSE file at the project root for the complete license terms and disclaimer.
#
# Evaluate the three released RoboTwin 2.0 checkpoints in sequence.

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/evaluate_common.sh"
evaluate_models robotwin "$@"
