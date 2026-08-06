#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
output="results/plots/euroc_mh01_backend_ablation.png"

python3 src/superpoint_slam/scripts/visualize_euroc_mh01_backend_ablation.py \
  --output "${output}"

if command -v xdg-open >/dev/null 2>&1 && [[ -n "${DISPLAY:-}" ]]; then
  xdg-open "${output}" >/dev/null 2>&1 &
fi
