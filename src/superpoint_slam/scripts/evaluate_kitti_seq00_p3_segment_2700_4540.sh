#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

start_index="${START_INDEX:-2700}"
end_index="${END_INDEX:-4540}"
result_root="${RESULT_ROOT:-results/kitti_p3_segment_${start_index}_${end_index}}"

exec python3 src/superpoint_slam/scripts/evaluate_kitti_seq00_p3_ablation.py \
  --start-index "${start_index}" \
  --end-index "${end_index}" \
  --p3-index-offset "${start_index}" \
  --max-pose-jump 0 \
  --result-root "${result_root}"
