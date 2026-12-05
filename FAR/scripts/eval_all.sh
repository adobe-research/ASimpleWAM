#!/usr/bin/env bash
# Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
#
# This file constitutes Licensed Materials under the Adobe Research License.
# Use is limited to noncommercial research purposes.
# See the LICENSE file at the project root for the complete license terms and disclaimer.
#
# Run the existing evaluator once for each released backbone.

set -euo pipefail

usage() {
    printf 'Usage: bash %s {LIBERO|RoboTwin2.0} SIMULATOR OUTPUT_ROOT\n' "$0"
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
if [[ $# -ne 3 ]]; then
    usage >&2
    exit 2
fi

benchmark=$1
simulator=$2
output_root=$3
case "$benchmark" in
    LIBERO) export MUJOCO_GL="${MUJOCO_GL:-egl}" ;;
    RoboTwin2.0) ;;
    *) usage >&2; exit 2 ;;
esac

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
for config in "$repo_root/configs/$benchmark/"*.json; do
    backbone=${config##*/}
    backbone=${backbone%.json}
    python "$repo_root/eval.py" --benchmark "$benchmark" --backbone "$backbone" \
        --simulator "$simulator" --output "$output_root/$backbone"
done
