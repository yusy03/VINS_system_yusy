#!/usr/bin/env bash
set -euo pipefail
cd "${HOME}/ros2_ws"
exec ros2 launch superpoint_slam kitti_model_matrix_visualization_launch.py
