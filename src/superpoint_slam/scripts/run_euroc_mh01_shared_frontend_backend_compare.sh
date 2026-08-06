#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"
mkdir -p results/deep_vo_euroc results/vins_fusion_euroc_mh01_superpoint
rm -f results/deep_vo_euroc/mh01_shared_frontend_custom_backend.csv
rm -f results/vins_fusion_euroc_mh01_superpoint/vio.csv

echo "Shared frontend experiment: SuperPoint + LightGlue"
echo "  Backend A: custom BA + loop closure + PGO"
echo "  Backend B: original VINS sliding-window estimator"
echo "  Shared feature budget: 150 keypoints per image"
echo "RViz is disabled during recording. Visualize the saved results afterward."

exec ros2 launch superpoint_slam kitti_stereo_tensor_launch.py \
  dataset_dir:="${HOME}/ros2_ws/results/euroc_kitti_like" \
  sequence_path:="${HOME}/ros2_ws/results/euroc_kitti_like/sequences/00" \
  rate_hz:=5.0 \
  start_index:=0 \
  end_index:=-1 \
  loop:=false \
  launch_rviz:=false \
  run_vins_fusion:=true \
  vins_use_external_features:=true \
  vins_external_feature_max_count:=150 \
  publish_vins_fusion_file:=false \
  publish_orbslam3:=false \
  publish_orbslam3_live:=false \
  vins_config_path:="${HOME}/ros2_ws/src/VINS-Fusion-ROS2/config/euroc/euroc_stereo_superpoint_backend_compare.yaml" \
  metrics_csv_path:="${HOME}/ros2_ws/results/deep_vo_euroc/mh01_shared_frontend_custom_backend.csv" \
  camera_fx:=436.244295647 \
  camera_fy:=436.244295647 \
  camera_cx:=364.441234589 \
  camera_cy:=256.951675415 \
  camera_baseline:=0.110077842 \
  superpoint_max_keypoints:=150 \
  vo_require_forward_motion:=false \
  vo_max_translation_per_frame:=2.0 \
  vo_max_velocity_mps:=30.0
