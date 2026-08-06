import os
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation as R_scipy
from tf2_ros import TransformBroadcaster


class KittiTrajectoryPublisher(Node):
    """Publish a saved KITTI-format trajectory as ROS Path/Odometry."""

    def __init__(self):
        super().__init__('kitti_trajectory_publisher')

        trajectory_path = self.declare_parameter('trajectory_path', '').value
        self.trajectory_path = Path(os.path.expanduser(str(trajectory_path)))
        self.path_topic = self.declare_parameter(
            'topics.path',
            '/orbslam3/trajectory',
        ).value
        self.odom_topic = self.declare_parameter(
            'topics.odometry',
            '/orbslam3/odometry',
        ).value
        self.world_frame_id = self.declare_parameter('frames.world', 'world').value
        self.child_frame_id = self.declare_parameter(
            'frames.child',
            'orbslam3_camera',
        ).value
        self.publish_tf = bool(self.declare_parameter('publish_tf', True).value)
        self.rate_hz = max(0.1, float(self.declare_parameter('rate_hz', 1.0).value))
        self.convert_optical_to_ros = bool(
            self.declare_parameter('convert_optical_to_ros', True).value
        )
        self.visualization_clear_on_start = bool(
            self.declare_parameter('visualization.clear_on_start', True).value
        )
        self.visualization_startup_clear_repeats = max(
            1,
            int(self.declare_parameter('visualization.startup_clear_repeats', 5).value),
        )
        self.ros_from_optical = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ], dtype=np.float64)

        self.poses = self.load_poses(self.trajectory_path)
        self.path_msg = self.make_path(self.poses)
        self.last_odom = Odometry()
        self.last_odom.header.frame_id = self.world_frame_id
        self.last_odom.child_frame_id = self.child_frame_id

        path_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.path_pub = self.create_publisher(PathMsg, self.path_topic, path_qos)
        self.odom_pub = self.create_publisher(Odometry, self.odom_topic, 10)
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_tf else None
        self.startup_clear_count = 0
        self.ready_to_publish_path = not self.visualization_clear_on_start
        if self.visualization_clear_on_start:
            self.publish_empty_path()
            self.startup_clear_timer = self.create_timer(
                0.2,
                self.clear_startup_visualization_callback,
            )
        self.timer = self.create_timer(1.0 / self.rate_hz, self.publish)

        self.get_logger().info(
            f'Loaded trajectory: {self.trajectory_path} '
            f'poses={len(self.poses)}, topic={self.path_topic}'
        )

    def publish_empty_path(self):
        empty_path = PathMsg()
        empty_path.header.frame_id = self.world_frame_id
        empty_path.header.stamp = self.get_clock().now().to_msg()
        self.path_pub.publish(empty_path)

    def clear_startup_visualization_callback(self):
        self.publish_empty_path()
        self.startup_clear_count += 1
        if self.startup_clear_count >= self.visualization_startup_clear_repeats:
            self.ready_to_publish_path = True
            self.stop_startup_clear_timer()

    def stop_startup_clear_timer(self):
        timer = getattr(self, 'startup_clear_timer', None)
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
            self.startup_clear_timer = None

    def load_poses(self, trajectory_path):
        if not trajectory_path.is_file():
            raise RuntimeError(f'Trajectory file not found: {trajectory_path}')

        poses = []
        with open(trajectory_path, 'r', encoding='utf-8') as trajectory_file:
            for line in trajectory_file:
                values = np.fromstring(line, sep=' ', dtype=np.float64)
                if values.size != 12:
                    continue
                pose = np.eye(4, dtype=np.float64)
                pose[:3, :4] = values.reshape((3, 4))
                poses.append(pose)

        if not poses:
            raise RuntimeError(f'No KITTI-format poses found in {trajectory_path}')
        return poses

    def make_path(self, poses):
        path_msg = PathMsg()
        path_msg.header.frame_id = self.world_frame_id
        for pose_matrix in poses:
            pose = self.pose_stamped_from_matrix(pose_matrix)
            path_msg.poses.append(pose)
        return path_msg

    def pose_stamped_from_matrix(self, pose_matrix):
        rotation = pose_matrix[:3, :3]
        translation = pose_matrix[:3, 3]
        if self.convert_optical_to_ros:
            rotation = self.ros_from_optical @ rotation @ self.ros_from_optical.T
            translation = self.ros_from_optical @ translation

        quat = R_scipy.from_matrix(rotation).as_quat()
        pose = PoseStamped()
        pose.header.frame_id = self.world_frame_id
        pose.pose.position.x = float(translation[0])
        pose.pose.position.y = float(translation[1])
        pose.pose.position.z = float(translation[2])
        pose.pose.orientation.x = float(quat[0])
        pose.pose.orientation.y = float(quat[1])
        pose.pose.orientation.z = float(quat[2])
        pose.pose.orientation.w = float(quat[3])
        return pose

    def publish(self):
        if not self.ready_to_publish_path:
            return

        stamp = self.get_clock().now().to_msg()
        self.path_msg.header.stamp = stamp
        for pose in self.path_msg.poses:
            pose.header.stamp = stamp
        self.path_pub.publish(self.path_msg)

        last_pose = self.path_msg.poses[-1]
        self.last_odom.header.stamp = stamp
        self.last_odom.pose.pose = last_pose.pose
        self.odom_pub.publish(self.last_odom)

        if self.tf_broadcaster is not None:
            transform = TransformStamped()
            transform.header.stamp = stamp
            transform.header.frame_id = self.world_frame_id
            transform.child_frame_id = self.child_frame_id
            transform.transform.translation.x = last_pose.pose.position.x
            transform.transform.translation.y = last_pose.pose.position.y
            transform.transform.translation.z = last_pose.pose.position.z
            transform.transform.rotation = last_pose.pose.orientation
            self.tf_broadcaster.sendTransform(transform)


def main(args=None):
    rclpy.init(args=args)
    node = KittiTrajectoryPublisher()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        node.get_logger().info('Keyboard interrupt, shutting down trajectory publisher.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
