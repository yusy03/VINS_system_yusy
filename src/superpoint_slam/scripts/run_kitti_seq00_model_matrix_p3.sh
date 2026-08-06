#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
echo "P3 now refers to the final P3-A4 frontend ablation."
exec src/superpoint_slam/scripts/run_kitti_seq00_p3_ablation.sh P3-A4
