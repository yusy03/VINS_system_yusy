#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
base_image="${KALIBR_BASE_IMAGE:-kalibr:ros1_20_04_base}"
image="${KALIBR_IMAGE:-kalibr:ros1_20_04}"
repo_dir="${KALIBR_REPO_DIR:-$HOME/.cache/kalibr}"

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not installed or not in PATH." >&2
  echo "Install Docker Engine first, then rerun this script." >&2
  exit 127
fi

if ! command -v git >/dev/null 2>&1; then
  echo "git is not installed or not in PATH." >&2
  exit 127
fi

mkdir -p "$(dirname "$repo_dir")"

if [ ! -d "$repo_dir/.git" ]; then
  git clone https://github.com/ethz-asl/kalibr.git "$repo_dir"
else
  git -C "$repo_dir" pull --ff-only
fi

docker build \
  -t "$base_image" \
  -f "$repo_dir/Dockerfile_ros1_20_04" \
  "$repo_dir"

docker build \
  -t "$image" \
  --build-arg "BASE_IMAGE=$base_image" \
  "$script_dir"

echo "Built Kalibr image: $image"
