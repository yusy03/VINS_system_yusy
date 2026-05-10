#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_params="$repo_root/superpoint_slam/vins_ocams_stereo_imu.yaml"
install_params="$repo_root/config/vins_ocams_stereo_imu.yaml"

if [ -f "$source_params" ]; then
  default_params="$source_params"
else
  default_params="$install_params"
fi

params_file="${1:-$default_params}"
metrics_file="${2:-}"
use_sim_time="${USE_SIM_TIME:-false}"

args=(--ros-args --params-file "$params_file" -p "use_sim_time:=$use_sim_time")
if [ -n "$metrics_file" ]; then
  args+=(-p "metrics.csv_path:=$metrics_file")
fi

ros2 run superpoint_slam stereo_tensor_pipeline "${args[@]}"
