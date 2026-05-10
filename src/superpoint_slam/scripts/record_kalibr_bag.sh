#!/usr/bin/env bash
set -euo pipefail

bag_dir="${1:-$HOME/ros2_ws/bags/kalibr_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname "$bag_dir")"

echo "Recording Kalibr ROS 2 bag to: $bag_dir"
echo "Topics: /left/image_raw /right/image_raw /imu/data_raw"

ros2 bag record \
  -o "$bag_dir" \
  /left/image_raw \
  /right/image_raw \
  /imu/data_raw
