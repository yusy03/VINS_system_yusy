#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

profiles=(frontend_only motion_ba sliding_window_ba full_backend)
for profile in "${profiles[@]}"; do
  deep_csv="results/deep_vo_euroc/mh01_ablation_${profile}.csv"
  if [[ ! -s "${deep_csv}" ]]; then
    echo "[skip] ${profile}: ${deep_csv} is missing"
    continue
  fi

  echo
  echo "===== ${profile} ====="
  python3 src/superpoint_slam/scripts/compare_euroc_deep_vins.py \
    --deep-csv "${deep_csv}" \
    --vins-csv results/vins_fusion_euroc_mh01/vio.csv \
    --converted-gt results/euroc_kitti_like/poses/00.txt \
    --converted-times results/euroc_kitti_like/sequences/00/times.txt \
    --euroc-gt "${HOME}/datasets/EuRoC/machine_hall/MH_01_easy/mav0/state_groundtruth_estimate0/data.csv" \
    --euroc-camera-csv "${HOME}/datasets/EuRoC/machine_hall/MH_01_easy/mav0/cam0/data.csv"
done
