#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
mkdir -p results/vins_fusion_euroc_mh01
rm -f results/vins_fusion_euroc_mh01/vio.csv

echo "Running B1: original VINS-Fusion stereo frontend and backend"
exec ros2 launch superpoint_slam euroc_vins_baseline_launch.py \
  sequence_path:="${HOME}/datasets/EuRoC/machine_hall/MH_01_easy" \
  config_path:="${HOME}/ros2_ws/src/VINS-Fusion-ROS2/config/euroc/euroc_stereo_ros2_ws.yaml" \
  rate_hz:=5.0 \
  start_delay_sec:=8.0
