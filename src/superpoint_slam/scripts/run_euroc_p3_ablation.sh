#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
mkdir -p results
exec 9>results/.p3_experiment.lock
if ! flock -n 9; then
  echo "Another P3 experiment is still running. Stop it before starting a new run." >&2
  exit 3
fi
sequence="${1:-}"
variant="${2:-}"

case "${variant}" in
  P3-A1) ransac_px=0.0; grid_rows=1; grid_cols=1; stereo_priority=false ;;
  P3-A2) ransac_px=1.5; grid_rows=1; grid_cols=1; stereo_priority=false ;;
  P3-A3) ransac_px=1.5; grid_rows=4; grid_cols=8; stereo_priority=false ;;
  P3-A4) ransac_px=1.5; grid_rows=4; grid_cols=8; stereo_priority=true ;;
  *) echo "Usage: $0 {MH01|MH03} {P3-A1|P3-A2|P3-A3|P3-A4}" >&2; exit 2 ;;
esac

case "${sequence}" in
  MH01)
    dataset_root="results/euroc_kitti_like"
    result_root="results/euroc_mh01_p3_ablation"
    shared_vins_root="results/vins_fusion_euroc_mh01_superpoint"
    config="src/VINS-Fusion-ROS2/config/euroc/euroc_stereo_superpoint_backend_compare.yaml"
    fx=422.502088241; fy=422.502088241; cx=364.454162598; cy=256.924709320
    default_end=3681
    ;;
  MH03)
    dataset_root="results/euroc_mh03_kitti_like"
    result_root="results/euroc_mh03_p3_ablation"
    shared_vins_root="results/vins_fusion_euroc_mh03_superpoint"
    config="src/VINS-Fusion-ROS2/config/euroc/euroc_stereo_mh03_superpoint_backend.yaml"
    fx=436.244295647; fy=436.244295647; cx=364.441234589; cy=256.951675415
    default_end=2699
    ;;
  *) echo "Usage: $0 {MH01|MH03} {P3-A1|P3-A2|P3-A3|P3-A4}" >&2; exit 2 ;;
esac

mkdir -p "${result_root}" "${shared_vins_root}"
anchor="${result_root}/${variant}_anchor.csv"
trajectory="${result_root}/${variant}_vio.csv"
shared_trajectory="${shared_vins_root}/vio.csv"
rm -f "${anchor}" "${trajectory}" "${shared_trajectory}"

save_trajectory() {
  if [[ -s "${shared_trajectory}" ]]; then
    cp -f "${shared_trajectory}" "${trajectory}"
    echo "Saved VINS trajectory: ${trajectory}"
  fi
}
trap save_trajectory EXIT

echo "Running EuRoC ${sequence} ${variant}"
ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
  dataset_dir:="${HOME}/ros2_ws/${dataset_root}" \
  sequence_path:="${HOME}/ros2_ws/${dataset_root}/sequences/00" \
  rate_hz:="${RATE_HZ:-5.0}" start_index:=0 \
  end_index:="${END_INDEX:-${default_end}}" loop:=false launch_rviz:=false \
  run_vins_fusion:=true vins_use_external_features:=true \
  vins_external_feature_max_count:=150 \
  vins_external_feature_ransac_px:="${ransac_px}" \
  vins_external_feature_stereo_priority:="${stereo_priority}" \
  vins_external_feature_grid_rows:="${grid_rows}" \
  vins_external_feature_grid_cols:="${grid_cols}" \
  vins_external_feature_frontend_only:=true \
  publish_vins_fusion_file:=false publish_orbslam3:=false publish_orbslam3_live:=false \
  vins_config_path:="${HOME}/ros2_ws/${config}" \
  metrics_csv_path:="${HOME}/ros2_ws/${anchor}" \
  superpoint_max_keypoints:=400 \
  camera_fx:="${fx}" camera_fy:="${fy}" camera_cx:="${cx}" camera_cy:="${cy}" \
  camera_baseline:=0.110077842 vo_require_forward_motion:=false \
  vo_max_translation_per_frame:=2.0 vo_max_velocity_mps:=30.0 \
  motion_ba_enable:=false sliding_window_ba_enable:=false mapping_enable:=false \
  use_keyframe_references:=false loop_closure_enable:=false pose_graph_enable:=false \
  pose_graph_output_smoothing_enable:=false
