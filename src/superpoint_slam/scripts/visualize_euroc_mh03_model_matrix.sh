#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

required=(
  results/vins_fusion_euroc_mh03/vio.csv
  results/euroc_mh03_model_matrix/B2_superpoint_lightglue_pnp.csv
  results/euroc_mh03_model_matrix/P1_sliding_window_ba.csv
  results/euroc_mh03_model_matrix/P2_loop_pgo.csv
  results/euroc_mh03_model_matrix/P3_custom_anchor.csv
  results/vins_fusion_euroc_mh03_superpoint/vio.csv
)
for path in "${required[@]}"; do
  if [[ ! -s "${path}" ]]; then
    echo "Missing trajectory: ${path}" >&2
    echo "Run the corresponding MH03 model-matrix experiment first." >&2
    exit 1
  fi
done

exec ros2 launch superpoint_slam euroc_trajectory_comparison_launch.py \
  deep_csv:="${HOME}/ros2_ws/results/euroc_mh03_model_matrix/P2_loop_pgo.csv" \
  ablation_frontend_only_csv:="${HOME}/ros2_ws/results/euroc_mh03_model_matrix/B2_superpoint_lightglue_pnp.csv" \
  ablation_sliding_window_ba_csv:="${HOME}/ros2_ws/results/euroc_mh03_model_matrix/P1_sliding_window_ba.csv" \
  ablation_motion_ba_csv:="/tmp/euroc_mh03_matrix_unused_motion_ba.csv" \
  ablation_full_backend_csv:="/tmp/euroc_mh03_matrix_unused_full_backend.csv" \
  vins_csv:="${HOME}/ros2_ws/results/vins_fusion_euroc_mh03_superpoint/vio.csv" \
  vins_timestamp_anchor_csv:="${HOME}/ros2_ws/results/euroc_mh03_model_matrix/P3_custom_anchor.csv" \
  baseline_vins_csv:="${HOME}/ros2_ws/results/vins_fusion_euroc_mh03/vio.csv" \
  converted_gt:="${HOME}/ros2_ws/results/euroc_mh03_kitti_like/poses/00.txt" \
  converted_times:="${HOME}/ros2_ws/results/euroc_mh03_kitti_like/sequences/00/times.txt" \
  image_sequence_path:="${HOME}/ros2_ws/results/euroc_mh03_kitti_like/sequences/00" \
  show_images:=true \
  euroc_camera_csv:="${HOME}/datasets/EuRoC/machine_hall/MH_03_medium/mav0/cam0/data.csv" \
  vins_relative_to_first:=true \
  include_ablations:=true \
  truncate_gt_to_common_support:=false \
  rviz_config:="${HOME}/ros2_ws/install/superpoint_slam/share/superpoint_slam/rviz/euroc_model_matrix.rviz" \
  launch_rviz:=true
