#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

start_index="${START_INDEX:-2700}"
end_index="${END_INDEX:-4540}"
p3_frame_index_offset="${P3_FRAME_INDEX_OFFSET:-0}"

exec python3 src/superpoint_slam/scripts/evaluate_kitti_seq00_vins_backend_matrix.py \
  --start-index "${start_index}" \
  --end-index "${end_index}" \
  --p3-frame-index-offset "${p3_frame_index_offset}"
