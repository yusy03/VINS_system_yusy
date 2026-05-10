#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <bag_dir> [extra ros2 bag play args...]"
  exit 1
fi

bag_dir="$1"
shift

echo "Replaying SLAM bag: $bag_dir"
ros2 bag play "$bag_dir" --clock "$@"
