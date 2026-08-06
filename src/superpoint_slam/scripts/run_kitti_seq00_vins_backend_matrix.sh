#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

variant="${1:-}"
result_root="${RESULT_ROOT:-${HOME}/ros2_ws/results/kitti_vins_backend_matrix}"
start_index="${START_INDEX:-2700}"
end_index="${END_INDEX:-4540}"
rate_hz="${RATE_HZ:-3.0}"

mkdir -p "${result_root}"

case "${variant}" in
  B2)
    output="${result_root}/B2_superpoint_lightglue_pnp.csv"
    rm -f "${output}"
    echo "Running B2: SuperPoint + LightGlue frontend, PnP backend, Loop Fusion Off"
    exec ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
      dataset_dir:="${HOME}/datasets/KITTI/odometry/dataset" \
      sequence_path:="${HOME}/datasets/KITTI/odometry/dataset/sequences/00" \
      rate_hz:="${RATE_HZ:-10.0}" \
      start_index:="${start_index}" \
      end_index:="${end_index}" \
      loop:=false shutdown_on_sequence_end:=true launch_rviz:=false \
      run_vins_fusion:=false publish_vins_fusion_file:=false \
      publish_orbslam3:=false publish_orbslam3_live:=false \
      metrics_csv_path:="${output}" \
      superpoint_max_keypoints:=150 \
      camera_fx:=718.856 camera_fy:=718.856 \
      camera_cx:=607.1928 camera_cy:=185.2157 \
      camera_baseline:=0.537165718864418 \
      vo_require_forward_motion:=false \
      vo_max_translation_per_frame:=5.0 \
      vo_max_velocity_mps:=60.0 \
      motion_ba_enable:=false sliding_window_ba_enable:=false \
      mapping_enable:=false use_keyframe_references:=false \
      loop_closure_enable:=false pose_graph_enable:=false \
      pose_graph_output_smoothing_enable:=false
    ;;
  P1)
    anchor="${result_root}/P1_anchor.csv"
    trajectory="${result_root}/P1_vio.csv"
    shared_vins_dir="${HOME}/ros2_ws/results/vins_fusion_kitti_seq00_superpoint"
    shared_trajectory="${shared_vins_dir}/vio.csv"
    mkdir -p "${shared_vins_dir}"
    rm -f "${anchor}" "${trajectory}" "${shared_trajectory}"
    save_trajectory() {
      if [[ -s "${shared_trajectory}" ]]; then
        cp -f "${shared_trajectory}" "${trajectory}"
        echo "Saved VINS trajectory: ${trajectory}"
      else
        echo "No VINS trajectory was saved for P1" >&2
      fi
    }
    trap save_trajectory EXIT
    echo "Running P1: SuperPoint + LightGlue frontend, VINS local backend, Loop Fusion Off"
    ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
      dataset_dir:="${HOME}/datasets/KITTI/odometry/dataset" \
      sequence_path:="${HOME}/datasets/KITTI/odometry/dataset/sequences/00" \
      rate_hz:="${rate_hz}" \
      start_index:="${start_index}" \
      end_index:="${end_index}" \
      loop:=false shutdown_on_sequence_end:=true launch_rviz:=false \
      run_vins_fusion:=true vins_use_external_features:=true \
      vins_external_feature_max_count:=200 \
      vins_external_feature_ransac_px:=0.0 \
      vins_external_feature_stereo_priority:=false \
      vins_external_feature_require_stereo:="${VINS_REQUIRE_STEREO:-true}" \
      vins_external_feature_min_stereo_count:="${VINS_MIN_STEREO_COUNT:-120}" \
      vins_external_feature_max_new_ratio:="${VINS_MAX_NEW_RATIO:-0.25}" \
      vins_external_feature_min_tracked_ratio:="${VINS_MIN_TRACKED_RATIO:-0.35}" \
      vins_external_feature_max_track_displacement_px:="${VINS_MAX_TRACK_DISPLACEMENT_PX:-180.0}" \
      vins_external_feature_max_velocity:="${VINS_MAX_NORMALIZED_VELOCITY:-8.0}" \
      vins_external_feature_grid_rows:=1 \
      vins_external_feature_grid_cols:=1 \
      vins_external_feature_frontend_only:=true \
      publish_vins_fusion_file:=false \
      publish_orbslam3:=false publish_orbslam3_live:=false \
      vins_config_path:="${HOME}/ros2_ws/src/VINS-Fusion-ROS2/config/kitti_odom/kitti_config00-02_superpoint_backend.yaml" \
      metrics_csv_path:="${anchor}" \
      superpoint_max_keypoints:=400 \
      camera_fx:=718.856 camera_fy:=718.856 \
      camera_cx:=607.1928 camera_cy:=185.2157 \
      camera_baseline:=0.537165718864418 \
      vo_require_forward_motion:=false \
      vo_max_translation_per_frame:=5.0 \
      vo_max_velocity_mps:=60.0 \
      motion_ba_enable:=false sliding_window_ba_enable:=false \
      mapping_enable:=false use_keyframe_references:=false \
      loop_closure_enable:=false pose_graph_enable:=false \
      pose_graph_output_smoothing_enable:=false
    ;;
  P2)
    anchor="${result_root}/P2_anchor.csv"
    trajectory="${result_root}/P2_vio.csv"
    shared_vins_dir="${HOME}/ros2_ws/results/vins_fusion_kitti_seq00_superpoint"
    loop_trajectory="${shared_vins_dir}/vio_loop.csv"
    mkdir -p "${shared_vins_dir}"
    rm -f "${anchor}" "${trajectory}" "${shared_vins_dir}/vio.csv" "${loop_trajectory}"
    save_trajectory() {
      if [[ -s "${loop_trajectory}" ]]; then
        cp -f "${loop_trajectory}" "${trajectory}"
        echo "Saved VINS Loop Fusion trajectory: ${trajectory}"
      else
        echo "No VINS Loop Fusion trajectory was saved for P2" >&2
      fi
    }
    trap save_trajectory EXIT
    echo "Running P2: SuperPoint + LightGlue frontend, VINS local backend, Loop Fusion On"
    ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
      dataset_dir:="${HOME}/datasets/KITTI/odometry/dataset" \
      sequence_path:="${HOME}/datasets/KITTI/odometry/dataset/sequences/00" \
      rate_hz:="${rate_hz}" \
      start_index:="${start_index}" \
      end_index:="${end_index}" \
      loop:=false shutdown_on_sequence_end:=true launch_rviz:=false \
      run_vins_fusion:=true run_vins_loop_fusion:=true \
      vins_use_external_features:=true \
      vins_external_feature_max_count:=200 \
      vins_external_feature_ransac_px:=0.0 \
      vins_external_feature_stereo_priority:=false \
      vins_external_feature_require_stereo:="${VINS_REQUIRE_STEREO:-true}" \
      vins_external_feature_min_stereo_count:="${VINS_MIN_STEREO_COUNT:-120}" \
      vins_external_feature_max_new_ratio:="${VINS_MAX_NEW_RATIO:-0.25}" \
      vins_external_feature_min_tracked_ratio:="${VINS_MIN_TRACKED_RATIO:-0.35}" \
      vins_external_feature_max_track_displacement_px:="${VINS_MAX_TRACK_DISPLACEMENT_PX:-180.0}" \
      vins_external_feature_max_velocity:="${VINS_MAX_NORMALIZED_VELOCITY:-8.0}" \
      vins_external_feature_grid_rows:=1 \
      vins_external_feature_grid_cols:=1 \
      vins_external_feature_frontend_only:=true \
      publish_vins_fusion_file:=false \
      publish_orbslam3:=false publish_orbslam3_live:=false \
      vins_config_path:="${HOME}/ros2_ws/src/VINS-Fusion-ROS2/config/kitti_odom/kitti_config00-02_superpoint_backend.yaml" \
      metrics_csv_path:="${anchor}" \
      superpoint_max_keypoints:=400 \
      camera_fx:=718.856 camera_fy:=718.856 \
      camera_cx:=607.1928 camera_cy:=185.2157 \
      camera_baseline:=0.537165718864418 \
      vo_require_forward_motion:=false \
      vo_max_translation_per_frame:=5.0 \
      vo_max_velocity_mps:=60.0 \
      motion_ba_enable:=false sliding_window_ba_enable:=false \
      mapping_enable:=false use_keyframe_references:=false \
      loop_closure_enable:=false pose_graph_enable:=false \
      pose_graph_output_smoothing_enable:=false
    ;;
  P3)
    anchor="${result_root}/P3_anchor.csv"
    trajectory="${result_root}/P3_vio.csv"
    original_vins_dir="${HOME}/ros2_ws/results/vins_fusion_ros2_kitti_seq00"
    loop_trajectory="${original_vins_dir}/vio_loop.csv"
    mkdir -p "${original_vins_dir}"
    rm -f "${anchor}" "${trajectory}" "${original_vins_dir}/vio.csv" "${loop_trajectory}"
    save_trajectory() {
      if [[ -s "${loop_trajectory}" ]]; then
        cp -f "${loop_trajectory}" "${trajectory}"
        echo "Saved original VINS Loop Fusion trajectory: ${trajectory}"
      else
        echo "No VINS Loop Fusion trajectory was saved for P3" >&2
      fi
    }
    trap save_trajectory EXIT
    echo "Running P3: original VINS-Fusion frontend, VINS local backend, Loop Fusion On"
    # The original VINS tracker needs an initialization history.  Starting it
    # directly at the evaluated segment causes repeated estimator reboots.
    p3_start_index="${P3_START_INDEX:-0}"
    ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
      dataset_dir:="${HOME}/datasets/KITTI/odometry/dataset" \
      sequence_path:="${HOME}/datasets/KITTI/odometry/dataset/sequences/00" \
      rate_hz:="${rate_hz}" \
      start_index:="${p3_start_index}" \
      end_index:="${end_index}" \
      loop:=false shutdown_on_sequence_end:=true launch_rviz:=false \
      run_vins_fusion:=true run_vins_loop_fusion:=true \
      vins_use_external_features:=false \
      publish_vins_fusion_file:=false \
      publish_orbslam3:=false publish_orbslam3_live:=false \
      vins_config_path:="${HOME}/ros2_ws/src/VINS-Fusion-ROS2/config/kitti_odom/kitti_config00-02_ros2_ws.yaml" \
      metrics_csv_path:="${anchor}" \
      superpoint_max_keypoints:=150 \
      camera_fx:=718.856 camera_fy:=718.856 \
      camera_cx:=607.1928 camera_cy:=185.2157 \
      camera_baseline:=0.537165718864418 \
      motion_ba_enable:=false sliding_window_ba_enable:=false \
      mapping_enable:=false use_keyframe_references:=false \
      loop_closure_enable:=false pose_graph_enable:=false \
      pose_graph_output_smoothing_enable:=false
    ;;
  *)
    echo "Usage: $0 {B2|P1|P2|P3}" >&2
    echo "B1 is read from results/vins_fusion_ros2_kitti_seq00/vio.txt by the evaluator." >&2
    exit 2
    ;;
esac
