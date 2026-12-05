#!/usr/bin/env bash
# Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
#
# This file constitutes Licensed Materials under the Adobe Research License.
# Use is limited to noncommercial research purposes.
# See the LICENSE file at the project root for the complete license terms and disclaimer.
#
# Run all three models through the shared evaluation command.

evaluate_models() {
  local benchmark="$1"
  shift

  if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash scripts/evaluate_${benchmark}.sh SIM_ROOT [OUTPUT_ROOT]" >&2
    return 2
  fi

  local sim_root="$1"
  local output_root="${2:-results/$benchmark}"
  local model
  for model in fastwam imagewam fasterwam; do
    python -m l1ft.evaluate \
      --model "$model" --benchmark "$benchmark" \
      --sim-root "$sim_root" --output "$output_root/$model"
  done
}
