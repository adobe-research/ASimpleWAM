#!/usr/bin/env bash
# Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
#
# This file constitutes Licensed Materials under the Adobe Research License.
# Use is limited to noncommercial research purposes.
# See the LICENSE file at the project root for the complete license terms and disclaimer.
#
# Launch the selected backbone with the benchmark's default GPU topology.

set -euo pipefail

usage() {
    printf 'Usage: bash %s {LIBERO|RoboTwin2.0} BACKBONE [train.py options]\n' "$0"
    printf '%s\n' 'Both arguments are required. See README.md for checkpoint/backbone choices.'
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi
if [[ $# -lt 2 ]]; then
    usage >&2
    exit 2
fi

benchmark=$1
backbone=$2
shift 2
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$repo_root/configs/$benchmark/$backbone.json" ]]; then
    printf 'Unknown benchmark/backbone combination: %s / %s\n' "$benchmark" "$backbone" >&2
    exit 2
fi

case "$benchmark" in
    LIBERO)
        dataset=libero
        launch=(--standalone --nnodes=1 --nproc_per_node=8)
        ;;
    RoboTwin2.0)
        if [[ ! "${NODE_RANK:-}" =~ ^[0-7]$ || -z "${MASTER_ADDR:-}" ]]; then
            printf '%s\n' 'Set NODE_RANK to 0..7 and MASTER_ADDR to the rank-0 hostname or IP.' >&2
            exit 2
        fi
        dataset=robotwin
        launch=(--nnodes=8 --nproc_per_node=8 --node_rank="$NODE_RANK"
                --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}")
        ;;
    *) usage >&2; exit 2 ;;
esac

exec torchrun "${launch[@]}" "$repo_root/train.py" \
    --data "$repo_root/data/$dataset" --output "$repo_root/outputs/${dataset}_${backbone}" \
    "$@" --benchmark "$benchmark" --backbone "$backbone"
