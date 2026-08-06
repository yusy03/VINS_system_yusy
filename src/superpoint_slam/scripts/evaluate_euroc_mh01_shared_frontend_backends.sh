#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

python3 src/superpoint_slam/scripts/compare_euroc_deep_vins.py \
  --deep-csv results/deep_vo_euroc/mh01_shared_frontend_custom_backend.csv \
  --vins-csv results/vins_fusion_euroc_mh01_superpoint/vio.csv \
  --converted-gt results/euroc_kitti_like/poses/00.txt \
  --converted-times results/euroc_kitti_like/sequences/00/times.txt \
  --euroc-gt "${HOME}/datasets/EuRoC/machine_hall/MH_01_easy/mav0/state_groundtruth_estimate0/data.csv" \
  --euroc-camera-csv "${HOME}/datasets/EuRoC/machine_hall/MH_01_easy/mav0/cam0/data.csv" \
  --vins-relative-to-first
