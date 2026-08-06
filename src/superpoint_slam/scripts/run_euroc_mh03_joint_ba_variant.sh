#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

variant="${1:-}"
case "${variant}" in
  P1-J)
    output="results/euroc_mh03_model_matrix/P1_joint_sliding_window_ba.csv"
    global_args=(
      loop_closure_enable:=false
      pose_graph_enable:=false
      pose_graph_output_smoothing_enable:=false
    )
    ;;
  P2-J)
    output="results/euroc_mh03_model_matrix/P2_joint_loop_pgo.csv"
    global_args=(
      loop_closure_enable:=true
      pose_graph_enable:=true
      pose_graph_output_smoothing_enable:=true
    )
    ;;
  *)
    echo "Usage: $0 {P1-J|P2-J}" >&2
    exit 2
    ;;
esac

mkdir -p "$(dirname "${output}")"
rm -f "${output}"
echo "Running EuRoC MH03 ${variant}: ${output}"

exec ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
  dataset_dir:="${HOME}/ros2_ws/results/euroc_mh03_kitti_like" \
  sequence_path:="${HOME}/ros2_ws/results/euroc_mh03_kitti_like/sequences/00" \
  rate_hz:=5.0 start_index:=0 end_index:=-1 loop:=false launch_rviz:=false \
  run_vins_fusion:=false publish_vins_fusion_file:=false \
  publish_orbslam3:=false publish_orbslam3_live:=false \
  metrics_csv_path:="${HOME}/ros2_ws/${output}" \
  superpoint_max_keypoints:=300 \
  camera_fx:=436.244295647 camera_fy:=436.244295647 \
  camera_cx:=364.441234589 camera_cy:=256.951675415 \
  camera_baseline:=0.110077842 \
  vo_require_forward_motion:=false vo_max_translation_per_frame:=2.0 \
  vo_max_velocity_mps:=30.0 motion_ba_enable:=false \
  sliding_window_ba_enable:=true sliding_window_ba_joint_enable:=true \
  sliding_window_ba_joint_max_landmarks:=120 \
  sliding_window_ba_joint_interval_frames:=5 \
  sliding_window_ba_min_improvement_px:=0.10 \
  sliding_window_ba_min_improvement_ratio:=0.10 \
  sliding_window_ba_max_correction_m:=0.25 \
  sliding_window_ba_max_correction_deg:=2.0 \
  mapping_enable:=true use_keyframe_references:=true \
  recent_keyframes:=5 min_keyframe_reference_inliers:=60 \
  keyframe_consistency_check:=true \
  keyframe_max_translation_diff:=0.50 \
  keyframe_max_rotation_diff_deg:=5.0 \
  keyframe_min_inlier_ratio:=1.10 \
  "${global_args[@]}"
