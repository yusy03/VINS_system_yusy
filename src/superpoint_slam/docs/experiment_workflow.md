# SuperPoint/SuperGlue Stereo SLAM Experiment Workflow

## 1. Record A Repeatable Dataset

Run the camera/IMU pipeline, then record the topics used by the SLAM node:

```bash
cd ~/ros2_ws/src
./superpoint_slam/scripts/record_slam_bag.sh
```

You can also pass a custom output directory:

```bash
./superpoint_slam/scripts/record_slam_bag.sh ~/ros2_ws/bags/rotation_test_01
```

## 2. Run The Pipeline With CSV Metrics

```bash
cd ~/ros2_ws/src
./superpoint_slam/scripts/run_pipeline_with_metrics.sh
```

By default, metrics are written to `~/.ros/superpoint_slam_metrics_YYYYMMDD_HHMMSS.csv`.
To choose a specific output path:

```bash
./superpoint_slam/scripts/run_pipeline_with_metrics.sh \
  ./superpoint_slam/superpoint_slam/stereo_params.yaml \
  ~/ros2_ws/logs/rotation_test_01_metrics.csv
```

## 3. Replay The Same Bag For Parameter Comparisons

In one terminal:

```bash
cd ~/ros2_ws/src
./superpoint_slam/scripts/replay_slam_bag.sh ~/ros2_ws/bags/rotation_test_01
```

In another terminal, run the SLAM node with the parameter set you want to evaluate.
For bag replay, set `USE_SIM_TIME=true` so the node follows the bag clock:

```bash
USE_SIM_TIME=true ./superpoint_slam/scripts/run_pipeline_with_metrics.sh \
  ./superpoint_slam/superpoint_slam/stereo_params.yaml \
  ~/ros2_ws/logs/rotation_test_01_metrics.csv
```

Compare the resulting CSV files by `processing_time_ms`, `stereo_matches`,
`temporal_matches`, `pnp_inliers`, `pnp_reprojection_error_px`, and `tracking_lost`.
