#!/usr/bin/env bash
set -euo pipefail

image="${KALIBR_IMAGE:-kalibr:ros1_20_04}"
data_dir="${1:-$HOME/ros2_ws/bags/kalibr}"
shift || true

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not installed or not in PATH." >&2
  exit 127
fi

mkdir -p "$data_dir"
data_dir="$(realpath "$data_dir")"

cmd="${*:-exec bash}"
docker_args=(
  run --rm -it
  --net=host
  -v "$data_dir:/data:rw"
)

if [ -n "${DISPLAY:-}" ]; then
  if command -v xhost >/dev/null 2>&1; then
    xhost +local:root >/dev/null 2>&1 || true
  fi
  docker_args+=(
    -e DISPLAY
    -e QT_X11_NO_MITSHM=1
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw
  )
fi

docker "${docker_args[@]}" "$image" \
  "source /catkin_ws/devel/setup.bash && cd /data && $cmd"
