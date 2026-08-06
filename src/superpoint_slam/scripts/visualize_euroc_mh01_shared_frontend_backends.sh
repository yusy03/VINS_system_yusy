#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

deep_csv="results/deep_vo_euroc/mh01_shared_frontend_custom_backend.csv"
vins_csv="results/vins_fusion_euroc_mh01_superpoint/vio.csv"

if [[ ! -s "${deep_csv}" ]]; then
  echo "Missing custom backend result: ${deep_csv}" >&2
  echo "Run run_euroc_mh01_shared_frontend_backend_compare.sh first." >&2
  exit 1
fi
if [[ ! -s "${vins_csv}" ]]; then
  echo "Missing VINS backend result: ${vins_csv}" >&2
  echo "Run run_euroc_mh01_shared_frontend_backend_compare.sh first." >&2
  exit 1
fi

exec ros2 launch superpoint_slam euroc_trajectory_comparison_launch.py \
  deep_csv:="${HOME}/ros2_ws/${deep_csv}" \
  vins_csv:="${HOME}/ros2_ws/${vins_csv}" \
  converted_gt:="${HOME}/ros2_ws/results/euroc_kitti_like/poses/00.txt" \
  converted_times:="${HOME}/ros2_ws/results/euroc_kitti_like/sequences/00/times.txt" \
  euroc_camera_csv:="${HOME}/datasets/EuRoC/machine_hall/MH_01_easy/mav0/cam0/data.csv" \
  vins_relative_to_first:=true \
  include_ablations:=false \
  truncate_gt_to_common_support:=true \
  rviz_config:="${HOME}/ros2_ws/install/superpoint_slam/share/superpoint_slam/rviz/shared_frontend_backend_comparison.rviz" \
  launch_rviz:=true
