#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 <data_dir> <ros1_bag_file> <target_yaml> <camchain_yaml> [imu_yaml]" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_docker="$script_dir/../docker/kalibr/run.sh"

data_dir="$(realpath "$1")"
bag_name="$(basename "$2")"
target_name="$(basename "$3")"
camchain_name="$(basename "$4")"
imu_name="$(basename "${5:-kalibr_imu_ocams.yaml}")"

"$run_docker" "$data_dir" \
  "rosrun kalibr kalibr_calibrate_imu_camera \
    --bag /data/$bag_name \
    --target /data/$target_name \
    --cam /data/$camchain_name \
    --imu /data/$imu_name"
