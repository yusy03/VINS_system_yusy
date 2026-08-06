#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

python3 src/superpoint_slam/scripts/compare_euroc_deep_vins.py \
  --deep-csv results/deep_vo_euroc/mh05_rotation_gate_2p5.csv \
  --vins-csv results/vins_fusion_euroc_mh05/vio.csv \
  --converted-gt results/euroc_mh05_kitti_like/poses/00.txt \
  --converted-times results/euroc_mh05_kitti_like/sequences/00/times.txt \
  --euroc-gt "${HOME}/datasets/EuRoC/machine_hall/MH_05_difficult/mav0/state_groundtruth_estimate0/data.csv" \
  --euroc-camera-csv "${HOME}/datasets/EuRoC/machine_hall/MH_05_difficult/mav0/cam0/data.csv"
