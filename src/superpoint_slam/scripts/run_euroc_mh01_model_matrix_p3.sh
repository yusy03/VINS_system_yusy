#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
echo "Running P3: SuperPoint + LightGlue + original VINS backend"
exec src/superpoint_slam/scripts/run_euroc_mh01_shared_frontend_backend_compare.sh
