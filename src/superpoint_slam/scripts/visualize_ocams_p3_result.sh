#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
sequence="${1:-02}"
result_dir="results/ocams_p3/sequence_${sequence}"
trajectory="${result_dir}/P3-A4_trajectory_kitti.txt"
dataset_root="${OCAMS_DATASET_ROOT:-}"
sequence_path=""
rviz_config="${HOME}/ros2_ws/src/superpoint_slam/rviz/ocams_p3.rviz"

if [[ ! -s "${rviz_config}" ]]; then
  rviz_config="${HOME}/ros2_ws/install/superpoint_slam/share/superpoint_slam/rviz/ocams_p3.rviz"
fi

if [[ -n "${dataset_root}" ]]; then
  sequence_path="${dataset_root}/sequences/${sequence}"
fi

if [[ ! -s "${trajectory}" ]]; then
  echo "Trajectory not found: ${trajectory}" >&2
  echo "Run summarize_ocams_p3_result.py or run_ocams_dataset_p3.sh first." >&2
  exit 2
fi

set +u
source /opt/ros/humble/setup.bash
source install/setup.bash
set -u

image_pid=""
rqt_pid=""
keypoint_view_pid=""
keypoint_pid=""
if [[ -n "${sequence_path}" && -d "${sequence_path}/image_0" && -d "${sequence_path}/image_1" ]]; then
  shopt -s nullglob
  left_images=("${sequence_path}/image_0"/*)
  right_images=("${sequence_path}/image_1"/*)
  shopt -u nullglob
  echo "Video sequence: ${sequence_path}"
  echo "  left frames:  ${#left_images[@]}"
  echo "  right frames: ${#right_images[@]}"
  echo "  image rate:   ${IMAGE_RATE_HZ:-${RATE_HZ:-10.0}} Hz"

  ros2 run superpoint_slam kitti_stereo_publisher --ros-args \
    -p dataset_dir:="${dataset_root}" \
    -p sequence_path:="${sequence_path}" \
    -p sequence:="'${sequence}'" \
    -p rate_hz:="${IMAGE_RATE_HZ:-${RATE_HZ:-10.0}}" \
    -p start_index:="${START_INDEX:-0}" \
    -p end_index:="${END_INDEX:--1}" \
    -p loop:="${LOOP_VIDEO:-true}" \
    -p image_transform.rotate_180:="${VIDEO_ROTATE_180:-true}" \
    -p image_transform.swap_left_right:="${VIDEO_SWAP_LEFT_RIGHT:-false}" \
    -p start_delay_sec:=0.5 \
    -p publish_ground_truth:=false \
    -p topics.left_image:=/left/image_rect \
    -p topics.right_image:=/right/image_rect \
    -p frames.left_camera:=ocams_left_camera \
    -p frames.right_camera:=ocams_right_camera \
    -p frames.world:=world \
    -p frames.convert_optical_to_ros:=false &
  image_pid=$!

  if [[ "${SHOW_VIDEO_WINDOW:-true}" == "true" ]]; then
    ros2 run rqt_image_view rqt_image_view /left/image_rect &
    rqt_pid=$!
  fi

  if [[ "${SHOW_KEYPOINTS:-true}" == "true" ]]; then
    ros2 run superpoint_slam superpoint_keypoint_overlay --ros-args \
      -p input_topic:=/left/image_rect \
      -p right_input_topic:=/right/image_rect \
      -p output_topic:=/vo_compare/deep/keypoints \
      -p max_keypoints:="${KEYPOINT_MAX:-384}" \
      -p keypoint_threshold:="${KEYPOINT_THRESHOLD:-0.005}" \
      -p publish_every_n:="${KEYPOINT_EVERY_N:-2}" &
    keypoint_pid=$!

    if [[ "${SHOW_KEYPOINT_WINDOW:-true}" == "true" ]]; then
      ros2 run rqt_image_view rqt_image_view /vo_compare/deep/keypoints &
      keypoint_view_pid=$!
    fi
  fi
else
  echo "Image sequence not found; showing trajectory only." >&2
  echo "Set OCAMS_DATASET_ROOT to enable video playback." >&2
fi

ros2 run superpoint_slam kitti_trajectory_publisher --ros-args \
  -p trajectory_path:="${HOME}/ros2_ws/${trajectory}" \
  -p topics.path:=/vins_estimator/path_aligned \
  -p topics.odometry:=/vins_estimator/odometry \
  -p frames.world:=world \
  -p frames.child:=ocams_p3_camera \
  -p convert_optical_to_ros:=false \
  -p publish_tf:=true \
  -p rate_hz:=1.0 &
publisher_pid=$!

rviz2 -d "${rviz_config}"
kill "${publisher_pid}" 2>/dev/null || true
if [[ -n "${image_pid}" ]]; then
  kill "${image_pid}" 2>/dev/null || true
fi
if [[ -n "${rqt_pid}" ]]; then
  kill "${rqt_pid}" 2>/dev/null || true
fi
if [[ -n "${keypoint_pid}" ]]; then
  kill "${keypoint_pid}" 2>/dev/null || true
fi
if [[ -n "${keypoint_view_pid}" ]]; then
  kill "${keypoint_view_pid}" 2>/dev/null || true
fi
