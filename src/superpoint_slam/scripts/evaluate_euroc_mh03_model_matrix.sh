#!/usr/bin/env bash
set -euo pipefail
cd "${HOME}/ros2_ws"

exec python3 src/superpoint_slam/scripts/evaluate_euroc_mh01_model_matrix.py \
  --sequence-label MH03 \
  --converted-root results/euroc_mh03_kitti_like \
  --euroc-root "${HOME}/datasets/EuRoC/machine_hall/MH_03_medium" \
  --result-root results/euroc_mh03_model_matrix \
  --b1-csv results/vins_fusion_euroc_mh03/vio.csv \
  --p3-csv results/vins_fusion_euroc_mh03_superpoint/vio.csv \
  --p3-anchor results/euroc_mh03_model_matrix/P3_custom_anchor.csv \
  --include-joint-variants
