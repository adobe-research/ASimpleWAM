#!/usr/bin/env bash
# Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
#
# This file constitutes Licensed Materials under the Adobe Research License.
# Use is limited to noncommercial research purposes.
# See the LICENSE file at the project root for the complete license terms and disclaimer.
#
# Launch L1FT with the benchmark's default GPU topology.

set -euo pipefail

usage() {
    printf 'Usage: bash %s {LIBERO|RoboTwin2.0} {fastwam|imagewam|fasterwam} INIT [l1ft.train options]\n' "$0"
    printf '%s\n' \
        'INIT is the full pretrained policy checkpoint for the selected model and benchmark.' \
        'Simulator: LIBERO_ROOT/ROBOTWIN_ROOT or --sim-root; use --skip-evaluation to disable evaluation.' \
        'RoboTwin: set MACHINE_RANK=0..7 and MASTER_ADDR; MASTER_PORT defaults to 29500.' \
        'Defaults: data/<benchmark>, runs/<model>_<benchmark>; override with --data and --output.'
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi
if [[ $# -lt 3 ]]; then
    usage >&2
    exit 2
fi

benchmark=$1
model=$2
checkpoint=$3
shift 3
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

case "$model" in
    fastwam|imagewam|fasterwam) ;;
    *) usage >&2; exit 2 ;;
esac

case "$benchmark" in
    LIBERO)
        dataset=libero
        launch=(--config_file "$project_root/configs/accelerate.yaml")
        ;;
    RoboTwin2.0)
        if [[ ! "${MACHINE_RANK:-}" =~ ^[0-7]$ || -z "${MASTER_ADDR:-}" ]]; then
            printf '%s\n' 'Set MACHINE_RANK to 0..7 and MASTER_ADDR to the rank-0 hostname or IP.' >&2
            exit 2
        fi
        dataset=robotwin
        launch=(--config_file "$project_root/configs/accelerate.yaml"
                --num_machines 8 --num_processes 64 --machine_rank "$MACHINE_RANK"
                --main_process_ip "$MASTER_ADDR" --main_process_port "${MASTER_PORT:-29500}")
        ;;
    *) usage >&2; exit 2 ;;
esac

exec accelerate launch "${launch[@]}" -m l1ft.train \
    --data "$project_root/data/$dataset" --output "$project_root/runs/${model}_${dataset}" \
    --assets "$project_root/assets" "$@" \
    --model "$model" --benchmark "$dataset" --init "$checkpoint"
