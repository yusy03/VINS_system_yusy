#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <ros2_bag_folder> [output_ros1_bag]" >&2
  exit 2
fi

src_bag="$1"
dst_bag="${2:-${src_bag%/}.bag}"

if ! command -v rosbags-convert >/dev/null 2>&1; then
  echo "rosbags-convert is not installed." >&2
  echo "Install it with: python3 -m pip install --user -U 'rosbags>=0.9.12'" >&2
  exit 127
fi

rosbags-convert "$src_bag" \
  --dst "$dst_bag" \
  --exclude-topic /tf \
  --exclude-topic /tf_static

echo "Wrote ROS 1 bag: $dst_bag"
