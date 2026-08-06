# ORB-SLAM2/3 Comparison Plan

This package currently compares a lightweight OpenCV ORB stereo VO baseline
against the SuperPoint/LightGlue stereo VO backend. That OpenCV ORB baseline is
not ORB-SLAM2 or ORB-SLAM3.

For a fair ORB-SLAM2/3 comparison, run ORB-SLAM in stereo mode on the same input
sequence and compare saved trajectories against the same ground truth.

## Recommended protocol

1. Use KITTI odometry sequences first.
   - Start with `00`, then run `01` through `10`.
   - Use the same image pairs and calibration for all methods.

2. Run this package and save metrics.
   - The comparison CSV includes per-backend pose columns:
     `pose_tx`, `pose_ty`, `pose_tz`, `pose_qx`, `pose_qy`, `pose_qz`, `pose_qw`.
   - Export the deep backend trajectory from that CSV to TUM format.

3. Run ORB-SLAM3 stereo.
   - Use the official vocabulary file, usually `ORBvoc.txt`.
   - Use the KITTI stereo config matching the sequence calibration.
   - Save the estimated camera trajectory.

4. Evaluate both outputs with the same tool.
   - Preferred: `evo_ape` and `evo_rpe`.
   - Report ATE RMSE, RPE translation, RPE rotation, tracking failures, and FPS.

## Visual comparison in RViz

RViz is useful for qualitative checks, but final claims should use trajectory
metrics. The current RViz colors are:

- Blue: OpenCV ORB VO baseline.
- Green: SuperPoint/LightGlue VO.
- Yellow: KITTI ground truth path.

Add ORB-SLAM2/3 as a third trajectory only after its output is published or
converted into a ROS `nav_msgs/Path` topic.
