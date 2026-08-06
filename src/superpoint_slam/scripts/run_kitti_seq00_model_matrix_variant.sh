#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

variant="${1:-}"
case "${variant}" in
  P2)
    output="results/kitti_model_matrix/P2_loop_pgo.csv"
    backend_args=(
      motion_ba_enable:=false
      sliding_window_ba_enable:=true
      mapping_enable:=true
      use_keyframe_references:=false
      loop_closure_enable:=true
      pose_graph_enable:=true
      pose_graph_output_smoothing_enable:=true
    )
    ;;
  *)
    echo "Usage: $0 P2" >&2
    echo "B2 and P1 were replaced by the P3-A1..A4 frontend ablation." >&2
    exit 2
    ;;
esac

mkdir -p "$(dirname "${output}")"
rm -f "${output}"

echo "Running KITTI sequence 00 ${variant}"
echo "Custom-backend reference: SuperPoint(150) + LightGlue + PnP/BA/Loop/PGO"
echo "Output: ${output}"

exec ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
  dataset_dir:="${HOME}/datasets/KITTI/odometry/dataset" \
  sequence_path:="${HOME}/datasets/KITTI/odometry/dataset/sequences/00" \
  rate_hz:=10.0 \
  start_index:=0 \
  end_index:=-1 \
  loop:=false \
  launch_rviz:=false \
  run_vins_fusion:=false \
  publish_vins_fusion_file:=false \
  publish_orbslam3:=false \
  publish_orbslam3_live:=false \
  metrics_csv_path:="${HOME}/ros2_ws/${output}" \
  superpoint_max_keypoints:=150 \
  camera_fx:=718.856 \
  camera_fy:=718.856 \
  camera_cx:=607.1928 \
  camera_cy:=185.2157 \
  camera_baseline:=0.537165718864418 \
  vo_require_forward_motion:=false \
  vo_max_translation_per_frame:=5.0 \
  vo_max_velocity_mps:=60.0 \
  "${backend_args[@]}"
