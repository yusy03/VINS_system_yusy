#!/usr/bin/env bash
set -eo pipefail
cd "${HOME}/ros2_ws"
source /opt/ros/humble/setup.bash
source install/setup.bash
exec ros2 run superpoint_slam experiment_console
