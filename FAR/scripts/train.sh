#!/usr/bin/env bash
# Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
#
# This file constitutes Licensed Materials under the Adobe Research License.
# Use is limited to noncommercial research purposes.
# See the LICENSE file at the project root for the complete license terms and disclaimer.
#
# Launch training with the benchmark's default GPU topology.

set -euo pipefail

usage() {
    printf 'Usage: bash %s {LIBERO|RoboTwin2.0} [train.py options]\n' "$0"
    printf '%s\n' \
        'LIBERO: 1 node, 8 GPUs. RoboTwin2.0: 8 nodes, 8 GPUs each.' \
        'RoboTwin2.0: run on each node with NODE_RANK=0..7 and the same MASTER_ADDR.' \
        'MASTER_PORT defaults to 29500. Append train.py options to override defaults.' \
        'Run python train.py --help for all training options.'
}

if [[ $# -eq 0 ]]; then
    usage >&2
    exit 2
fi
for arg in "$@"; do
    if [[ "$arg" == "--help" || "$arg" == "-h" ]]; then
        usage
        exit 0
    fi
done

benchmark=$1
shift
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

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec torchrun "${launch[@]}" "$repo_root/train.py" \
    --benchmark "$benchmark" --backbone I-JEPA-H \
    --data "$repo_root/data/$dataset" --output "$repo_root/outputs/${dataset}_ijepa" "$@"
