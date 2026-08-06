#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

profile="${1:-}"
case "${profile}" in
  frontend_only)
    backend_args=(
      motion_ba_enable:=false
      sliding_window_ba_enable:=false
      use_keyframe_references:=false
      loop_closure_enable:=false
      pose_graph_enable:=false
      pose_graph_output_smoothing_enable:=false
    )
    ;;
  motion_ba)
    backend_args=(
      motion_ba_enable:=true
      sliding_window_ba_enable:=false
      use_keyframe_references:=false
      loop_closure_enable:=false
      pose_graph_enable:=false
      pose_graph_output_smoothing_enable:=false
    )
    ;;
  sliding_window_ba)
    backend_args=(
      motion_ba_enable:=true
      sliding_window_ba_enable:=true
      use_keyframe_references:=false
      loop_closure_enable:=false
      pose_graph_enable:=false
      pose_graph_output_smoothing_enable:=false
    )
    ;;
  full_backend)
    backend_args=(
      motion_ba_enable:=true
      sliding_window_ba_enable:=true
      use_keyframe_references:=false
      loop_closure_enable:=true
      pose_graph_enable:=true
      pose_graph_output_smoothing_enable:=true
    )
    ;;
  *)
    echo "Usage: $0 {frontend_only|motion_ba|sliding_window_ba|full_backend}" >&2
    exit 2
    ;;
esac

output="results/deep_vo_euroc/mh01_ablation_${profile}.csv"
mkdir -p "$(dirname "${output}")"
rm -f "${output}"

echo "Running MH01 backend ablation profile: ${profile}"
echo "Output: ${output}"
echo "Stop the launch with Ctrl-C after all 3682 frames have been published."

exec ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
  dataset_dir:="${HOME}/ros2_ws/results/euroc_kitti_like" \
  sequence_path:="${HOME}/ros2_ws/results/euroc_kitti_like/sequences/00" \
  rate_hz:=5.0 \
  start_index:=0 \
  end_index:=-1 \
  loop:=false \
  launch_rviz:=false \
  run_vins_fusion:=false \
  publish_vins_fusion_file:=false \
  publish_orbslam3:=false \
  publish_orbslam3_live:=false \
  metrics_csv_path:="${HOME}/ros2_ws/${output}" \
  camera_fx:=436.244295647 \
  camera_fy:=436.244295647 \
  camera_cx:=364.441234589 \
  camera_cy:=256.951675415 \
  camera_baseline:=0.110077842 \
  vo_require_forward_motion:=false \
  vo_max_translation_per_frame:=2.0 \
  vo_max_velocity_mps:=30.0 \
  "${backend_args[@]}"
