# VINS-Fusion Backend Integration Experiment

## Goal

Measure the contribution of the custom backend independently from the deep
feature frontend, then connect the proven global backend to VINS-Fusion.

## Current boundary

The custom Python pipeline currently owns both feature observations and backend
state. It is not a drop-in replacement for `vins/src/estimator/estimator.cpp`.
VINS-Fusion already exposes a cleaner integration boundary for global backend
work:

- `/vins_estimator/odometry`
- `/vins_estimator/keyframe_pose`
- `/vins_estimator/keyframe_point`
- rectified camera images

The original `loop_fusion` node consumes these streams. A custom loop/PGO node
can consume the same streams without changing VINS local estimation.

## Required comparisons

1. Original VINS local estimator without loop fusion.
2. Original VINS local estimator with original VINS loop fusion.
3. Original VINS local estimator with custom loop closure and PGO.
4. Deep frontend with the same custom backend.

Before comparison 3 is implemented, run the backend ablation profiles to
measure the custom implementation itself:

- `frontend_only`: stereo matching and frame-to-frame pose only.
- `motion_ba`: adds motion-only BA.
- `sliding_window_ba`: adds local window optimization.
- `full_backend`: adds loop closure, PGO, and correction smoothing.

After generating the profile CSV files, create the trajectory and metric figure:

```bash
src/superpoint_slam/scripts/visualize_euroc_mh01_backend_ablation.sh
```

Use identical camera calibration, frame range, timestamps, SE(3) alignment,
and RPE interval for every result. Report coverage beside ATE/RPE so a partial
trajectory cannot look artificially better.

## VINS adapter acceptance criteria

- Synchronize image, keyframe pose, and keyframe point by timestamp.
- Preserve VINS feature IDs and 3D/2D observations.
- Add one odometry edge per accepted VINS keyframe.
- Add a loop edge only after appearance and geometric verification.
- Reject excessive PGO corrections and remove rejected temporary loop edges.
- Publish a separate corrected path; never overwrite the baseline topic.
- Log loop count, accepted PGO count, correction magnitude, and processing time.

## Shared frontend experiment

The pipeline can publish persistent SuperPoint/LightGlue observations using the
legacy VINS `sensor_msgs/PointCloud` feature format. VINS must be launched with
`use_external_features:=true`; this disables its internal image tracker and
prevents duplicate feature frames.

```bash
src/superpoint_slam/scripts/run_euroc_mh01_shared_frontend_backend_compare.sh
```

Outputs:

- Custom backend: `results/deep_vo_euroc/mh01_shared_frontend_custom_backend.csv`
- VINS backend: `results/vins_fusion_euroc_mh01_superpoint/vio.csv`

Evaluate both trajectories on the same replay timestamp support:

```bash
src/superpoint_slam/scripts/evaluate_euroc_mh01_shared_frontend_backends.sh
```

Visualize GT and both backends in RViz:

```bash
src/superpoint_slam/scripts/visualize_euroc_mh01_shared_frontend_backends.sh
```
