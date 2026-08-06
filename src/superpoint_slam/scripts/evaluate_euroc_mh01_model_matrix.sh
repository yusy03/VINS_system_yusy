#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
exec python3 src/superpoint_slam/scripts/evaluate_euroc_mh01_model_matrix.py
