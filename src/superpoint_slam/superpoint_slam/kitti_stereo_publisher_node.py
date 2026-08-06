# flake8: noqa
import os
from pathlib import Path

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation as R_scipy
from sensor_msgs.msg import CameraInfo, Image


class KittiStereoPublisher(Node):
    """Publish KITTI odometry stereo frames as ROS image topics."""

    def __init__(self):
        super().__init__('kitti_stereo_publisher')
        self.bridge = CvBridge()

        self.dataset_dir = Path(os.path.expanduser(
            self.declare_parameter(
                'dataset_dir',
                '~/datasets/KITTI/odometry/dataset',
            ).value
        ))
        self.sequence = str(self.declare_parameter('sequence', '00').value).zfill(2)
        self.sequence_path_param = self.declare_parameter('sequence_path', '').value
        self.left_camera_index = int(self.declare_parameter('left_camera_index', 0).value)
        self.right_camera_index = int(self.declare_parameter('right_camera_index', 1).value)
        self.rate_hz = max(0.1, float(self.declare_parameter('rate_hz', 10.0).value))
        self.start_delay_sec = max(
            0.0,
            float(self.declare_parameter('start_delay_sec', 3.0).value),
        )
        self.start_index = max(0, int(self.declare_parameter('start_index', 0).value))
        self.end_index = int(self.declare_parameter('end_index', -1).value)
        self.loop = bool(self.declare_parameter('loop', False).value)
        self.rotate_180 = bool(
            self.declare_parameter('image_transform.rotate_180', False).value
        )
        self.swap_left_right = bool(
            self.declare_parameter('image_transform.swap_left_right', False).value
        )
        self.shutdown_on_sequence_finished = bool(
            self.declare_parameter('shutdown_on_sequence_finished', False).value
        )
        self.shutdown_delay_sec = max(
            0.0,
            float(self.declare_parameter('shutdown_delay_sec', 3.0).value),
        )
        self.publish_ground_truth = bool(
            self.declare_parameter('publish_ground_truth', True).value
        )
        self.use_kitti_timestamps = bool(
            self.declare_parameter('timestamps.use_kitti_times', True).value
        )
        self.poses_file_param = self.declare_parameter('poses_file', '').value

        self.left_topic = self.declare_parameter('topics.left_image', '/left/image_rect').value
        self.right_topic = self.declare_parameter('topics.right_image', '/right/image_rect').value
        self.left_info_topic = self.declare_parameter('topics.left_camera_info', '/left/camera_info').value
        self.right_info_topic = self.declare_parameter('topics.right_camera_info', '/right/camera_info').value
        self.gt_odom_topic = self.declare_parameter('topics.ground_truth_odom', '/kitti/ground_truth_odom').value
        self.gt_path_topic = self.declare_parameter('topics.ground_truth_path', '/kitti/ground_truth_path').value
        self.visualization_clear_on_start = bool(
            self.declare_parameter('visualization.clear_on_start', True).value
        )
        self.visualization_startup_clear_repeats = max(
            1,
            int(self.declare_parameter('visualization.startup_clear_repeats', 5).value),
        )

        self.left_frame_id = self.declare_parameter('frames.left_camera', 'kitti_left_camera').value
        self.right_frame_id = self.declare_parameter('frames.right_camera', 'kitti_right_camera').value
        self.world_frame_id = self.declare_parameter('frames.world', 'kitti_world').value
        self.convert_optical_to_ros = bool(
            self.declare_parameter('frames.convert_optical_to_ros', True).value
        )
        self.ros_from_optical = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ], dtype=np.float64)

        self.sequence_path = self.resolve_sequence_path()
        self.left_images = self.list_images(self.left_camera_index)
        self.right_images = self.list_images(self.right_camera_index)
        self.frame_count = min(len(self.left_images), len(self.right_images))
        if self.frame_count == 0:
            raise RuntimeError(f'No KITTI images found in {self.sequence_path}')

        if self.end_index < 0 or self.end_index >= self.frame_count:
            self.end_index = self.frame_count - 1
        if self.start_index > self.end_index:
            raise RuntimeError(
                f'Invalid KITTI frame range: {self.start_index}..{self.end_index}'
            )

        self.calib = self.load_calibration()
        self.times = self.load_times()
        self.left_info = self.make_camera_info(
            self.left_camera_index,
            self.left_frame_id,
        )
        self.right_info = self.make_camera_info(
            self.right_camera_index,
            self.right_frame_id,
        )
        self.poses = self.load_poses() if self.publish_ground_truth else []

        self.left_pub = self.create_publisher(Image, self.left_topic, 10)
        self.right_pub = self.create_publisher(Image, self.right_topic, 10)
        self.left_info_pub = self.create_publisher(CameraInfo, self.left_info_topic, 10)
        self.right_info_pub = self.create_publisher(CameraInfo, self.right_info_topic, 10)
        self.gt_odom_pub = self.create_publisher(Odometry, self.gt_odom_topic, 10)
        path_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.gt_path_pub = self.create_publisher(
            PathMsg,
            self.gt_path_topic,
            path_qos,
        )
        self.gt_path = PathMsg()
        self.gt_path.header.frame_id = self.world_frame_id
        self.startup_clear_count = 0

        self.index = self.start_index
        self.sequence_finished = False
        self.shutdown_timer = None
        self.playback_started = self.start_delay_sec <= 0.0
        self.playback_stamp_origin_ns = self.get_clock().now().nanoseconds
        if self.visualization_clear_on_start:
            self.publish_empty_ground_truth_path()
            self.startup_clear_timer = self.create_timer(
                0.2,
                self.clear_startup_visualization_callback,
            )
        if not self.playback_started:
            self.start_delay_timer = self.create_timer(
                self.start_delay_sec,
                self.start_playback_callback,
            )
        self.timer = self.create_timer(1.0 / self.rate_hz, self.timer_callback)

        self.get_logger().info(
            f'KITTI sequence {self.sequence} ready: {self.sequence_path}, '
            f'frames={self.start_index}..{self.end_index}, rate={self.rate_hz:.1f}Hz, '
            f'start_delay={self.start_delay_sec:.1f}s'
        )
        self.log_camera_model()

    def resolve_sequence_path(self):
        if self.sequence_path_param:
            sequence_path = Path(os.path.expanduser(self.sequence_path_param))
        elif (self.dataset_dir / 'sequences' / self.sequence).is_dir():
            sequence_path = self.dataset_dir / 'sequences' / self.sequence
        elif (self.dataset_dir / self.sequence).is_dir():
            sequence_path = self.dataset_dir / self.sequence
        else:
            sequence_path = self.dataset_dir

        if not sequence_path.is_dir():
            raise RuntimeError(f'KITTI sequence directory not found: {sequence_path}')
        return sequence_path

    def list_images(self, camera_index):
        image_dir = self.sequence_path / f'image_{camera_index}'
        if not image_dir.is_dir():
            raise RuntimeError(f'KITTI image directory not found: {image_dir}')

        images = []
        for pattern in ('*.png', '*.jpg', '*.jpeg'):
            images.extend(image_dir.glob(pattern))
        return sorted(images)

    def load_calibration(self):
        calib_path = self.sequence_path / 'calib.txt'
        if not calib_path.is_file():
            raise RuntimeError(f'KITTI calib.txt not found: {calib_path}')

        calib = {}
        with open(calib_path, 'r', encoding='utf-8') as calib_file:
            for line in calib_file:
                if ':' not in line:
                    continue
                key, value = line.split(':', 1)
                values = np.fromstring(value, sep=' ', dtype=np.float64)
                if values.size == 12:
                    calib[key.strip()] = values.reshape((3, 4))
        return calib

    def make_camera_info(self, camera_index, frame_id):
        projection = self.calib.get(f'P{camera_index}')
        if projection is None:
            raise RuntimeError(f'Projection P{camera_index} missing in KITTI calib.txt')

        sample = cv2.imread(str(self.list_images(camera_index)[0]), cv2.IMREAD_GRAYSCALE)
        if sample is None:
            raise RuntimeError(f'Cannot read sample image for camera {camera_index}')

        msg = CameraInfo()
        msg.header.frame_id = frame_id
        msg.width = int(sample.shape[1])
        msg.height = int(sample.shape[0])
        msg.distortion_model = 'plumb_bob'
        msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        msg.k = [
            float(projection[0, 0]), 0.0, float(projection[0, 2]),
            0.0, float(projection[1, 1]), float(projection[1, 2]),
            0.0, 0.0, 1.0,
        ]
        msg.r = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ]
        msg.p = projection.reshape(-1).astype(float).tolist()
        return msg

    def load_poses(self):
        pose_path = self.resolve_poses_file()
        if pose_path is None:
            self.get_logger().warn(
                'KITTI poses file not found. Ground truth trajectory is disabled.'
            )
            return []

        poses = []
        with open(pose_path, 'r', encoding='utf-8') as pose_file:
            for line in pose_file:
                values = np.fromstring(line, sep=' ', dtype=np.float64)
                if values.size == 12:
                    pose = np.eye(4, dtype=np.float64)
                    pose[:3, :] = values.reshape((3, 4))
                    poses.append(pose)
        self.get_logger().info(f'Loaded KITTI ground truth poses: {pose_path}')
        return poses

    def resolve_poses_file(self):
        if self.poses_file_param:
            pose_path = Path(os.path.expanduser(self.poses_file_param))
            return pose_path if pose_path.is_file() else None

        candidates = [
            self.dataset_dir / 'poses' / f'{self.sequence}.txt',
            self.sequence_path.parent.parent / 'poses' / f'{self.sequence}.txt',
            self.sequence_path.parent / 'poses' / f'{self.sequence}.txt',
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def load_times(self):
        times_path = self.sequence_path / 'times.txt'
        if not times_path.is_file():
            self.get_logger().warn(
                f'KITTI times.txt not found: {times_path}. Using wall-clock timestamps.'
            )
            return []

        times = []
        with open(times_path, 'r', encoding='utf-8') as times_file:
            for line in times_file:
                value = line.strip()
                if value:
                    times.append(float(value))

        if len(times) < self.frame_count:
            self.get_logger().warn(
                f'KITTI times.txt has {len(times)} entries for {self.frame_count} frames. '
                'Using wall-clock timestamps.'
            )
            return []
        return times

    def log_camera_model(self):
        p_left = np.array(self.left_info.p, dtype=np.float64).reshape((3, 4))
        p_right = np.array(self.right_info.p, dtype=np.float64).reshape((3, 4))
        fx = p_left[0, 0]
        baseline = abs((p_left[0, 3] - p_right[0, 3]) / fx)
        self.get_logger().info(
            f'KITTI camera model: fx={fx:.3f}, fy={p_left[1, 1]:.3f}, '
            f'cx={p_left[0, 2]:.3f}, cy={p_left[1, 2]:.3f}, '
            f'baseline={baseline:.6f}m'
        )

    def publish_empty_ground_truth_path(self):
        empty_path = PathMsg()
        empty_path.header.frame_id = self.world_frame_id
        empty_path.header.stamp = self.get_clock().now().to_msg()
        self.gt_path_pub.publish(empty_path)

    def clear_startup_visualization_callback(self):
        if self.gt_path.poses:
            self.stop_startup_clear_timer()
            return

        self.publish_empty_ground_truth_path()
        self.startup_clear_count += 1
        if self.startup_clear_count >= self.visualization_startup_clear_repeats:
            self.stop_startup_clear_timer()

    def stop_startup_clear_timer(self):
        timer = getattr(self, 'startup_clear_timer', None)
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
            self.startup_clear_timer = None

    def start_playback_callback(self):
        self.playback_started = True
        self.playback_stamp_origin_ns = self.get_clock().now().nanoseconds
        timer = getattr(self, 'start_delay_timer', None)
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
            self.start_delay_timer = None
        self.get_logger().info('KITTI playback started.')

    def stamp_for_index(self, index):
        if (
            self.use_kitti_timestamps and
            self.times and
            self.start_index < len(self.times) and
            index < len(self.times)
        ):
            dataset_dt = float(self.times[index] - self.times[self.start_index])
            stamp_ns = self.playback_stamp_origin_ns + int(dataset_dt * 1.0e9)
            return TimeMsg(
                sec=int(stamp_ns // 1_000_000_000),
                nanosec=int(stamp_ns % 1_000_000_000),
            )
        return self.get_clock().now().to_msg()

    def timer_callback(self):
        if not self.playback_started:
            return

        if self.index > self.end_index:
            if not self.loop:
                if not self.sequence_finished:
                    self.get_logger().info('KITTI sequence finished.')
                    self.sequence_finished = True
                    self.gt_path.header.stamp = self.get_clock().now().to_msg()
                    self.gt_path_pub.publish(self.gt_path)
                    if self.shutdown_on_sequence_finished:
                        self.timer.cancel()
                        self.shutdown_timer = self.create_timer(
                            self.shutdown_delay_sec,
                            self.shutdown_after_sequence,
                        )
                return
            self.index = self.start_index
            self.sequence_finished = False
            self.gt_path.poses.clear()

        left = cv2.imread(str(self.left_images[self.index]), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(self.right_images[self.index]), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            self.get_logger().warn(f'Skipping unreadable KITTI frame {self.index}')
            self.index += 1
            return
        if self.rotate_180:
            left = cv2.rotate(left, cv2.ROTATE_180)
            right = cv2.rotate(right, cv2.ROTATE_180)
        if self.swap_left_right:
            left, right = right, left

        stamp = self.stamp_for_index(self.index)
        self.publish_image_pair(left, right, stamp)
        self.publish_ground_truth_pose(stamp)
        self.index += 1

    def shutdown_after_sequence(self):
        if self.shutdown_timer is not None:
            self.shutdown_timer.cancel()
        self.get_logger().info('Shutting down after sequence completion.')
        rclpy.shutdown()

    def publish_image_pair(self, left, right, stamp):
        left_msg = self.bridge.cv2_to_imgmsg(left, encoding='mono8')
        right_msg = self.bridge.cv2_to_imgmsg(right, encoding='mono8')
        left_msg.header.stamp = stamp
        right_msg.header.stamp = stamp
        left_msg.header.frame_id = self.left_frame_id
        right_msg.header.frame_id = self.right_frame_id

        self.left_info.header.stamp = stamp
        self.right_info.header.stamp = stamp

        self.left_info_pub.publish(self.left_info)
        self.right_info_pub.publish(self.right_info)
        self.left_pub.publish(left_msg)
        self.right_pub.publish(right_msg)

    def publish_ground_truth_pose(self, stamp):
        if not self.poses or self.index >= len(self.poses):
            return

        pose_matrix = self.poses[self.index]
        rotation = pose_matrix[:3, :3]
        translation = pose_matrix[:3, 3]
        if self.convert_optical_to_ros:
            rotation = self.ros_from_optical @ rotation @ self.ros_from_optical.T
            translation = self.ros_from_optical @ translation

        quat = R_scipy.from_matrix(rotation).as_quat()

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.world_frame_id
        odom.child_frame_id = self.left_frame_id
        odom.pose.pose.position.x = float(translation[0])
        odom.pose.pose.position.y = float(translation[1])
        odom.pose.pose.position.z = float(translation[2])
        odom.pose.pose.orientation.x = float(quat[0])
        odom.pose.pose.orientation.y = float(quat[1])
        odom.pose.pose.orientation.z = float(quat[2])
        odom.pose.pose.orientation.w = float(quat[3])
        self.gt_odom_pub.publish(odom)

        pose = PoseStamped()
        pose.header = odom.header
        pose.pose = odom.pose.pose
        self.gt_path.header.stamp = stamp
        self.gt_path.poses.append(pose)
        self.gt_path_pub.publish(self.gt_path)


def main(args=None):
    rclpy.init(args=args)
    node = KittiStereoPublisher()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        node.get_logger().info('Keyboard interrupt, shutting down KITTI publisher.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
