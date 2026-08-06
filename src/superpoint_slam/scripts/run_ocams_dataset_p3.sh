#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
sequence="${1:-00}"
if [[ ! "${sequence}" =~ ^0[0-7]$ ]]; then
  echo "Usage: $0 {00|01|02|03|04|05|06|07}" >&2
  exit 2
fi

dataset_root="${OCAMS_DATASET_ROOT:-/media/yusy/C85CC8C15CC8AC0E/drone_project/datasets/ocams_stereo_20260624}"
sequence_path="${dataset_root}/sequences/${sequence}"
if [[ ! -d "${sequence_path}/image_0" || ! -d "${sequence_path}/image_1" ]]; then
  echo "Dataset sequence not found: ${sequence_path}" >&2
  exit 2
fi
calibration_values="$(python3 - "${sequence_path}/calib.txt" <<'PY'
import sys
from pathlib import Path

calib_path = Path(sys.argv[1])
if not calib_path.is_file():
    raise SystemExit(f'Calibration file not found: {calib_path}')

matrices = {}
for line in calib_path.read_text(encoding='utf-8').splitlines():
    if ':' not in line:
        continue
    name, values = line.split(':', 1)
    matrices[name.strip()] = [float(v) for v in values.split()]

p0 = matrices.get('P0')
p1 = matrices.get('P1')
if p0 is None or p1 is None or len(p0) != 12 or len(p1) != 12:
    raise SystemExit(f'Invalid KITTI calibration file: {calib_path}')

fx = p0[0]
fy = p0[5]
cx = p0[2]
cy = p0[6]
baseline = abs((p0[3] - p1[3]) / fx) if fx != 0.0 else 0.0
print(f'{fx} {fy} {cx} {cy} {baseline}')
PY
)"
read -r camera_fx camera_fy camera_cx camera_cy camera_baseline <<< "${calibration_values}"

cuda_available="$(python3 -c 'import torch; print("true" if torch.cuda.is_available() else "false")' 2>/dev/null || echo false)"
if [[ "${FAST_MODE:-false}" == "true" && "${cuda_available}" == "true" ]]; then
  default_rate_hz=10.0
  default_max_keypoints=400
elif [[ "${FAST_MODE:-false}" == "true" ]]; then
  # Keep the publisher below the measured CPU throughput. Publishing faster
  # drops intermediate frames and destabilizes persistent feature IDs.
  default_rate_hz=0.7
  default_max_keypoints=200
else
  default_rate_hz=0.7
  default_max_keypoints=400
fi
rate_hz="${RATE_HZ:-${default_rate_hz}}"
max_keypoints="${MAX_KEYPOINTS:-${default_max_keypoints}}"
max_epipolar_error="${MAX_EPIPOLAR:-3.0}"
min_disparity="${MIN_DISPARITY:-1.0}"
max_depth="${MAX_DEPTH:-30.0}"
visualize="${VISUALIZE:-true}"
launch_rviz="${LAUNCH_RVIZ:-${visualize}}"
publish_match_image="${PUBLISH_MATCH_IMAGE:-${visualize}}"
vins_require_stereo="${VINS_REQUIRE_STEREO:-true}"
vins_min_stereo="${VINS_MIN_STEREO:-30}"
vins_max_new_ratio="${VINS_MAX_NEW_RATIO:-0.35}"
vins_min_tracked_ratio="${VINS_MIN_TRACKED_RATIO:-0.25}"
vins_max_track_displacement_px="${VINS_MAX_TRACK_DISPLACEMENT_PX:-80.0}"
vins_max_normalized_velocity="${VINS_MAX_NORMALIZED_VELOCITY:-6.0}"

if [[ "${cuda_available}" != "true" ]] && awk "BEGIN {exit !(${rate_hz} > 0.8)}"; then
  echo "WARNING: CUDA is unavailable and RATE_HZ=${rate_hz} exceeds measured CPU throughput." >&2
  echo "         Frame drops can cause trajectory jitter; use RATE_HZ=0.7 for stable tracking." >&2
fi

mkdir -p results results/ocams_p3/sequence_${sequence} results/vins_fusion_ocams_p3
exec 9>results/.p3_experiment.lock
if ! flock -n 9; then
  echo "Another P3 experiment is still running." >&2
  exit 3
fi

anchor="results/ocams_p3/sequence_${sequence}/P3-A4_anchor.csv"
trajectory="results/ocams_p3/sequence_${sequence}/P3-A4_vio.csv"
shared_trajectory="results/vins_fusion_ocams_p3/vio.csv"
rm -f "${anchor}" "${trajectory}" "${shared_trajectory}"

save_trajectory() {
  if [[ -s "${shared_trajectory}" ]]; then
    cp -f "${shared_trajectory}" "${trajectory}"
    echo "Saved trajectory: ${trajectory}"
  fi
  if [[ -s "${anchor}" && -s "${trajectory}" ]]; then
    python3 src/superpoint_slam/scripts/summarize_ocams_p3_result.py \
      --anchor-csv "${anchor}" \
      --vio-csv "${trajectory}" \
      --output-dir "results/ocams_p3/sequence_${sequence}" || true
  elif [[ -s "${anchor}" ]]; then
    echo "Saved frontend metrics: ${anchor}"
    echo "No VINS trajectory was available for final trajectory visualization." >&2
  fi
}
trap save_trajectory EXIT

echo "Running oCamS sequence ${sequence} with P3-A4"
echo "Ground truth: unavailable; publishing raw VINS path"
echo "CUDA available: ${cuda_available}"
echo "Playback: ${rate_hz} Hz, SuperPoint max keypoints: ${max_keypoints}"
echo "Stereo filter: epipolar<=${max_epipolar_error}px, disparity>${min_disparity}px, depth<=${max_depth}m"
echo "Camera model from calib.txt: fx=${camera_fx}, fy=${camera_fy}, cx=${camera_cx}, cy=${camera_cy}, baseline=${camera_baseline}m"
echo "Visualization: rviz=${launch_rviz}, stereo_match_image=${publish_match_image}"
echo "VINS external features: require_stereo=${vins_require_stereo}, min_stereo=${vins_min_stereo}"
echo "VINS track gates: max_new_ratio=${vins_max_new_ratio}, min_tracked_ratio=${vins_min_tracked_ratio}, max_disp=${vins_max_track_displacement_px}px, max_norm_vel=${vins_max_normalized_velocity}"
ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
  dataset_dir:="${dataset_root}" sequence_path:="${sequence_path}" sequence:="${sequence}" \
  rate_hz:="${rate_hz}" start_index:="${START_INDEX:-0}" \
  end_index:="${END_INDEX:--1}" loop:=false playback_start_delay_sec:=5.0 \
  publish_ground_truth:=false launch_rviz:="${launch_rviz}" \
  rviz_config_path:="${HOME}/ros2_ws/install/superpoint_slam/share/superpoint_slam/rviz/ocams_p3.rviz" \
  run_vins_fusion:=true vins_use_external_features:=true \
  vins_external_feature_max_count:=200 vins_external_feature_ransac_px:=1.5 \
  vins_external_feature_stereo_priority:=true \
  vins_external_feature_require_stereo:="${vins_require_stereo}" \
  vins_external_feature_min_stereo_count:="${vins_min_stereo}" \
  vins_external_feature_max_new_ratio:="${vins_max_new_ratio}" \
  vins_external_feature_min_tracked_ratio:="${vins_min_tracked_ratio}" \
  vins_external_feature_max_track_displacement_px:="${vins_max_track_displacement_px}" \
  vins_external_feature_max_velocity:="${vins_max_normalized_velocity}" \
  vins_external_feature_grid_rows:=4 vins_external_feature_grid_cols:=8 \
  vins_external_feature_frontend_only:=true \
  vins_path_output_topic:=/vins_estimator/path_aligned \
  publish_vins_fusion_file:=false publish_orbslam3:=false publish_orbslam3_live:=false \
  vins_config_path:="${HOME}/ros2_ws/src/VINS-Fusion-ROS2/config/ocams/ocams_stereo_superpoint.yaml" \
  metrics_csv_path:="${HOME}/ros2_ws/${anchor}" \
  superpoint_max_keypoints:="${max_keypoints}" \
  publish_match_image:="${publish_match_image}" \
  clahe_enable:=true clahe_clip_limit:="${CLAHE_CLIP_LIMIT:-2.0}" clahe_grid_size:=8 \
  camera_fx:="${camera_fx}" camera_fy:="${camera_fy}" \
  camera_cx:="${camera_cx}" camera_cy:="${camera_cy}" camera_baseline:="${camera_baseline}" \
  triangulation_max_epipolar_error:="${max_epipolar_error}" triangulation_min_disparity:="${min_disparity}" \
  triangulation_min_depth:=0.15 triangulation_max_depth:="${max_depth}" \
  vo_require_forward_motion:=false vo_max_translation_per_frame:=2.0 \
  vo_max_velocity_mps:=20.0 motion_ba_enable:=false \
  sliding_window_ba_enable:=false mapping_enable:=false \
  use_keyframe_references:=false loop_closure_enable:=false \
  pose_graph_enable:=false pose_graph_output_smoothing_enable:=false
