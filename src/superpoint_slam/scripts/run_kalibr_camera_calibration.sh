#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <data_dir> <ros1_bag_file> <target_yaml> [left_topic] [right_topic]" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_docker="$script_dir/../docker/kalibr/run.sh"

data_dir="$(realpath "$1")"
bag_name="$(basename "$2")"
target_name="$(basename "$3")"
left_topic="${4:-/left/image_raw}"
right_topic="${5:-/right/image_raw}"

"$run_docker" "$data_dir" \
  "rosrun kalibr kalibr_calibrate_cameras \
    --bag /data/$bag_name \
    --target /data/$target_name \
    --models pinhole-radtan pinhole-radtan \
    --topics $left_topic $right_topic"
