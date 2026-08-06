#!/usr/bin/env bash
set -euo pipefail
cd "${HOME}/ros2_ws"
exec python3 src/superpoint_slam/scripts/evaluate_kitti_seq00_p3_ablation.py "$@"
