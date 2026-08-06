#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

mkdir -p results
exec 9>results/.p3_experiment.lock
if ! flock -n 9; then
  echo "Another P3 experiment is still running. Stop it before starting a new run." >&2
  exit 3
fi

variant="${1:-}"
case "${variant}" in
  P3-A1)
    label="Learned tracks only"
    ransac_px=0.0
    grid_rows=1
    grid_cols=1
    stereo_priority=false
    ;;
  P3-A2)
    label="A1 + temporal RANSAC"
    ransac_px=1.5
    grid_rows=1
    grid_cols=1
    stereo_priority=false
    ;;
  P3-A3)
    label="A2 + 4x8 spatial grid"
    ransac_px=1.5
    grid_rows=4
    grid_cols=8
    stereo_priority=false
    ;;
  P3-A4)
    label="A3 + stereo-depth priority (final P3)"
    ransac_px=1.5
    grid_rows=4
    grid_cols=8
    stereo_priority=true
    ;;
  *)
    echo "Usage: $0 {P3-A1|P3-A2|P3-A3|P3-A4}" >&2
    exit 2
    ;;
esac

result_root="${RESULT_ROOT:-${HOME}/ros2_ws/results/kitti_p3_ablation}"
shared_vins_dir="${SHARED_VINS_DIR:-${HOME}/ros2_ws/results/vins_fusion_kitti_seq00_superpoint}"
anchor_path="${result_root}/${variant}_anchor.csv"
trajectory_path="${result_root}/${variant}_vio.csv"
shared_trajectory="${shared_vins_dir}/vio.csv"
config_trajectory="${HOME}/ros2_ws/results/vins_fusion_kitti_seq00_superpoint/vio.csv"

mkdir -p "${result_root}" "${shared_vins_dir}"
rm -f "${anchor_path}" "${trajectory_path}" "${shared_trajectory}"
if [[ "${config_trajectory}" != "${shared_trajectory}" ]]; then
  rm -f "${config_trajectory}"
fi

save_trajectory() {
  local source_trajectory=""
  if [[ -s "${shared_trajectory}" ]]; then
    source_trajectory="${shared_trajectory}"
  elif [[ -s "${config_trajectory}" ]]; then
    source_trajectory="${config_trajectory}"
  fi
  if [[ -n "${source_trajectory}" ]]; then
    cp -f "${source_trajectory}" "${trajectory_path}"
    echo "Saved VINS trajectory: ${trajectory_path}"
  else
    echo "No VINS trajectory was saved for ${variant}" >&2
  fi
}
trap save_trajectory EXIT

echo "Running KITTI sequence 00 ${variant}: ${label}"
echo "Common backend: original VINS estimator, stereo VO, no loop closure"
echo "Playback: ${RATE_HZ:-3.0} Hz; start index: ${START_INDEX:-0}; end index: ${END_INDEX:--1}"

ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
  dataset_dir:="${HOME}/datasets/KITTI/odometry/dataset" \
  sequence_path:="${HOME}/datasets/KITTI/odometry/dataset/sequences/00" \
  rate_hz:="${RATE_HZ:-3.0}" \
  start_index:="${START_INDEX:-0}" \
  end_index:="${END_INDEX:--1}" \
  loop:=false \
  launch_rviz:=false \
  run_vins_fusion:=true \
  vins_use_external_features:=true \
  vins_external_feature_max_count:=200 \
  vins_external_feature_ransac_px:="${ransac_px}" \
  vins_external_feature_stereo_priority:="${stereo_priority}" \
  vins_external_feature_require_stereo:="${VINS_REQUIRE_STEREO:-true}" \
  vins_external_feature_min_stereo_count:="${VINS_MIN_STEREO_COUNT:-120}" \
  vins_external_feature_max_new_ratio:="${VINS_MAX_NEW_RATIO:-0.25}" \
  vins_external_feature_min_tracked_ratio:="${VINS_MIN_TRACKED_RATIO:-0.35}" \
  vins_external_feature_max_track_displacement_px:="${VINS_MAX_TRACK_DISPLACEMENT_PX:-180.0}" \
  vins_external_feature_max_velocity:="${VINS_MAX_NORMALIZED_VELOCITY:-8.0}" \
  vins_external_feature_grid_rows:="${grid_rows}" \
  vins_external_feature_grid_cols:="${grid_cols}" \
  vins_external_feature_frontend_only:=true \
  publish_vins_fusion_file:=false \
  publish_orbslam3:=false \
  publish_orbslam3_live:=false \
  vins_config_path:="${HOME}/ros2_ws/src/VINS-Fusion-ROS2/config/kitti_odom/kitti_config00-02_superpoint_backend.yaml" \
  metrics_csv_path:="${anchor_path}" \
  superpoint_max_keypoints:=400 \
  camera_fx:=718.856 \
  camera_fy:=718.856 \
  camera_cx:=607.1928 \
  camera_cy:=185.2157 \
  camera_baseline:=0.537165718864418 \
  vo_require_forward_motion:=false \
  vo_max_translation_per_frame:=5.0 \
  vo_max_velocity_mps:=60.0 \
  motion_ba_enable:=false \
  sliding_window_ba_enable:=false \
  mapping_enable:=false \
  use_keyframe_references:=false \
  loop_closure_enable:=false \
  pose_graph_enable:=false \
  pose_graph_output_smoothing_enable:=false
