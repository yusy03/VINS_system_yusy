#!/usr/bin/env bash
set -euo pipefail
cd "${HOME}/ros2_ws"
sequence="${1:-}"
end_index="${2:--1}"
case "${sequence}" in
  MH01)
    converted_root="results/euroc_kitti_like"
    euroc_root="${HOME}/datasets/EuRoC/machine_hall/MH_01_easy"
    result_root="results/euroc_mh01_p3_ablation"
    b1="results/vins_fusion_euroc_mh01/vio.csv"
    ;;
  MH03)
    converted_root="results/euroc_mh03_kitti_like"
    euroc_root="${HOME}/datasets/EuRoC/machine_hall/MH_03_medium"
    result_root="results/euroc_mh03_p3_ablation"
    b1="results/vins_fusion_euroc_mh03/vio.csv"
    ;;
  *) echo "Usage: $0 {MH01|MH03} [end_index]" >&2; exit 2 ;;
esac

exec ros2 launch superpoint_slam euroc_p3_ablation_visualization_launch.py \
  converted_gt:="${HOME}/ros2_ws/${converted_root}/poses/00.txt" \
  converted_times:="${HOME}/ros2_ws/${converted_root}/sequences/00/times.txt" \
  camera_csv:="${euroc_root}/mav0/cam0/data.csv" \
  b1_csv:="${HOME}/ros2_ws/${b1}" \
  result_root:="${HOME}/ros2_ws/${result_root}" \
  end_index:="${end_index}"
