#!/usr/bin/env bash
# Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
#
# This file constitutes Licensed Materials under the Adobe Research License.
# Use is limited to noncommercial research purposes.
# See the LICENSE file at the project root for the complete license terms and disclaimer.
#
# Download and extract the native training datasets.

set -euo pipefail

usage() {
  echo "Usage: bash scripts/prepare_data.sh {LIBERO|RoboTwin2.0} [DATA_ROOT]"
}

if [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
  usage
  exit 0
fi
if [[ $# -lt 1 || $# -gt 2 ]]; then
  usage >&2
  exit 2
fi

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$1" in
  LIBERO) dataset=libero ;;
  RoboTwin2.0) dataset=robotwin ;;
  *) usage >&2; exit 2 ;;
esac
data_root="${2:-$project_root/data/$dataset}"
mkdir -p "$data_root"
shopt -s nullglob

if [[ "$dataset" == "libero" ]]; then
  huggingface-cli download yuanty/LIBERO-fastwam --repo-type dataset \
    --include '*.tar.gz' --local-dir "$data_root"
  archives=("$data_root"/*.tar.gz)
  if [[ ${#archives[@]} -eq 0 ]]; then
    echo "No LIBERO .tar.gz archives found in $data_root" >&2
    exit 1
  fi
  for archive in "${archives[@]}"; do
    tar -xzf "$archive" -C "$data_root"
  done
else
  huggingface-cli download yuanty/robotwin2.0-fastwam --repo-type dataset \
    --local-dir "$data_root"
  export LC_ALL=C
  parts=("$data_root"/robotwin2.0.tar.gz.part-*)
  if [[ ${#parts[@]} -eq 0 ]]; then
    echo "No RoboTwin split archives found in $data_root" >&2
    exit 1
  fi
  cat "${parts[@]}" | tar -xzf - -C "$data_root"
  python -m l1ft.prepare_data "$data_root/robotwin2.0" \
    --output "$data_root/robotwin2.0/nonidle_ranges.json"
fi
