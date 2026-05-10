#!/usr/bin/env bash
set -euo pipefail

bag_dir="${1:-$HOME/ros2_ws/bags/superpoint_slam_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname "$bag_dir")"

echo "Recording SLAM bag to: $bag_dir"
ros2 bag record \
  -o "$bag_dir" \
  /left/image_raw \
  /right/image_raw \
  /imu/data_raw \
  /camera/odometry \
  /camera/stereo_matches \
  /camera/point_cloud \
  /world/point_cloud \
  /tf \
  /tf_static
