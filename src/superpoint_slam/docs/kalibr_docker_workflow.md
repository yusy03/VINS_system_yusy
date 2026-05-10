# Kalibr Docker Workflow

Kalibr is ROS 1 based, so this project runs it in Docker and converts ROS 2
bags to ROS 1 bag format before calibration.

## 0. Prerequisites

Install Docker Engine on the host. This machine currently needs the `docker`
command available in `PATH`.

Install the ROS 2 bag converter on the host:

```bash
python3 -m pip install --user -U 'rosbags>=0.9.12'
```

## 1. Build The Kalibr Image

```bash
cd ~/ros2_ws/src
./superpoint_slam/docker/kalibr/build_image.sh
```

The script clones the official `ethz-asl/kalibr` repository into
`~/.cache/kalibr`, builds its `Dockerfile_ros1_20_04`, then builds a small local
wrapper image named `kalibr:ros1_20_04`.

## 2. Record A ROS 2 Calibration Bag

In one terminal, start the sensor pipeline with raw images enabled:

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch superpoint_slam stereo_pipeline_launch.py
```

In another terminal:

```bash
cd ~/ros2_ws/src
./superpoint_slam/scripts/record_kalibr_bag.sh ~/ros2_ws/bags/kalibr_01
```

Record only standard ROS 2 message topics for Kalibr:

- `/left/image_raw`
- `/right/image_raw`
- `/imu/data_raw`

Move the camera slowly while the AprilGrid remains visible. Include roll, pitch,
yaw, forward/back, left/right, and up/down motion.

## 3. Convert The ROS 2 Bag To ROS 1

```bash
cd ~/ros2_ws/src
./superpoint_slam/scripts/convert_kalibr_bag_ros2_to_ros1.sh \
  ~/ros2_ws/bags/kalibr_01 \
  ~/ros2_ws/bags/kalibr_01/calib_01.bag
```

Put your target YAML and IMU YAML in the same data folder. The provided IMU
template is:

```bash
cp ~/ros2_ws/src/superpoint_slam/superpoint_slam/kalibr_imu_ocams.yaml \
  ~/ros2_ws/bags/kalibr_01/
```

Edit the AprilGrid target file before use. The example file has placeholder
dimensions:

```bash
cp ~/ros2_ws/src/superpoint_slam/superpoint_slam/kalibr_aprilgrid_example.yaml \
  ~/ros2_ws/bags/kalibr_01/aprilgrid.yaml
```

## 4. Run Stereo Camera Calibration

```bash
cd ~/ros2_ws/src
./superpoint_slam/scripts/run_kalibr_camera_calibration.sh \
  ~/ros2_ws/bags/kalibr_01 \
  ~/ros2_ws/bags/kalibr_01/calib_01.bag \
  ~/ros2_ws/bags/kalibr_01/aprilgrid.yaml
```

Kalibr writes a `camchain-*.yaml` result in the data directory.

## 5. Run Camera-IMU Calibration

Replace `camchain-calib_01.yaml` with the actual camchain file generated above.

```bash
cd ~/ros2_ws/src
./superpoint_slam/scripts/run_kalibr_imu_camera_calibration.sh \
  ~/ros2_ws/bags/kalibr_01 \
  ~/ros2_ws/bags/kalibr_01/calib_01.bag \
  ~/ros2_ws/bags/kalibr_01/aprilgrid.yaml \
  ~/ros2_ws/bags/kalibr_01/camchain-calib_01.yaml \
  ~/ros2_ws/bags/kalibr_01/kalibr_imu_ocams.yaml
```

Use the result to update:

- `ocams_ros2/config/left.yaml`
- `ocams_ros2/config/right.yaml`
- `superpoint_slam/superpoint_slam/vins_ocams_stereo_imu.yaml`

