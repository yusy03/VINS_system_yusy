import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R_scipy


class PathAlignmentNode(Node):
    """Publish a visualization-aligned copy of a path against a reference path."""

    def __init__(self):
        super().__init__('path_alignment')

        self.source_topic = self.declare_parameter(
            'topics.source_path',
            '/vins_estimator/path',
        ).value
        self.reference_topic = self.declare_parameter(
            'topics.reference_path',
            '/kitti/ground_truth_path',
        ).value
        self.aligned_topic = self.declare_parameter(
            'topics.aligned_path',
            '/vins_estimator/path_aligned',
        ).value
        self.min_heading_distance_m = float(
            self.declare_parameter('alignment.min_heading_distance_m', 2.0).value
        )
        self.flip_lateral = bool(
            self.declare_parameter('alignment.flip_lateral', False).value
        )
        self.max_step_m = float(
            self.declare_parameter('alignment.max_step_m', 30.0).value
        )

        self.reference_path = None
        self.source_path = None
        self.source_origin = None
        self.reference_origin = None
        self.rotation_2d = None

        self.create_subscription(Path, self.reference_topic, self.reference_callback, 10)
        self.create_subscription(Path, self.source_topic, self.source_callback, 10)
        self.aligned_pub = self.create_publisher(Path, self.aligned_topic, 10)

        self.get_logger().info(
            f'Path alignment ready: source={self.source_topic}, '
            f'reference={self.reference_topic}, aligned={self.aligned_topic}'
        )

    def reference_callback(self, msg):
        self.reference_path = msg
        if self.rotation_2d is None and self.source_path is not None:
            self.try_initialize_alignment()

    def source_callback(self, msg):
        self.source_path = msg
        if self.rotation_2d is None:
            self.try_initialize_alignment()
        self.publish_aligned_path()

    @staticmethod
    def positions(path_msg):
        return [
            np.array([
                pose.pose.position.x,
                pose.pose.position.y,
                pose.pose.position.z,
            ], dtype=np.float64)
            for pose in path_msg.poses
        ]

    def heading_vector(self, positions):
        if len(positions) < 2:
            return None
        origin = positions[0]
        for point in positions[1:]:
            delta = point - origin
            delta[2] = 0.0
            norm = float(np.linalg.norm(delta))
            if norm >= self.min_heading_distance_m:
                return delta / norm
        return None

    def try_initialize_alignment(self):
        if self.reference_path is None or self.source_path is None:
            return

        reference_positions = self.positions(self.reference_path)
        source_positions = self.positions(self.source_path)
        if not reference_positions or not source_positions:
            return

        reference_heading = self.heading_vector(reference_positions)
        source_heading = self.heading_vector(source_positions)
        if reference_heading is None or source_heading is None:
            return

        reference_yaw = math.atan2(reference_heading[1], reference_heading[0])
        source_yaw = math.atan2(source_heading[1], source_heading[0])
        yaw_delta = reference_yaw - source_yaw
        c = math.cos(yaw_delta)
        s = math.sin(yaw_delta)
        self.rotation_2d = np.array([
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self.source_origin = source_positions[0]
        self.reference_origin = reference_positions[0]
        self.get_logger().info(
            f'Initialized path alignment: yaw_delta={math.degrees(yaw_delta):.2f}deg, '
            f'flip_lateral={self.flip_lateral}, max_step={self.max_step_m:.1f}m'
        )

    def transform_position(self, position):
        local = position - self.source_origin
        if self.flip_lateral:
            local[1] = -local[1]
        return self.reference_origin + self.rotation_2d @ local

    def transform_orientation(self, orientation):
        quat = np.array([orientation.x, orientation.y, orientation.z, orientation.w])
        rotation = R_scipy.from_quat(quat)
        aligned_rotation = R_scipy.from_matrix(self.rotation_2d) * rotation
        q = aligned_rotation.as_quat()
        return q

    def publish_aligned_path(self):
        if (
            self.source_path is None or
            self.rotation_2d is None or
            self.source_origin is None or
            self.reference_origin is None
        ):
            return

        aligned = Path()
        aligned.header = self.source_path.header
        aligned.header.frame_id = self.reference_path.header.frame_id or aligned.header.frame_id

        last_accepted = None
        skipped = 0
        for pose_stamped in self.source_path.poses:
            pose = PoseStamped()
            pose.header = pose_stamped.header
            pose.header.frame_id = aligned.header.frame_id
            position = np.array([
                pose_stamped.pose.position.x,
                pose_stamped.pose.position.y,
                pose_stamped.pose.position.z,
            ], dtype=np.float64)
            aligned_position = self.transform_position(position)
            if last_accepted is not None:
                step = float(np.linalg.norm(aligned_position - last_accepted))
                if self.max_step_m > 0.0 and step > self.max_step_m:
                    skipped += 1
                    continue
            pose.pose.position.x = float(aligned_position[0])
            pose.pose.position.y = float(aligned_position[1])
            pose.pose.position.z = float(aligned_position[2])
            q = self.transform_orientation(pose_stamped.pose.orientation)
            pose.pose.orientation.x = float(q[0])
            pose.pose.orientation.y = float(q[1])
            pose.pose.orientation.z = float(q[2])
            pose.pose.orientation.w = float(q[3])
            aligned.poses.append(pose)
            last_accepted = aligned_position

        self.aligned_pub.publish(aligned)
        if skipped:
            self.get_logger().warn(
                f'Skipped {skipped} VINS pose jump(s) larger than {self.max_step_m:.1f}m',
                throttle_duration_sec=2.0,
            )


def main(args=None):
    rclpy.init(args=args)
    node = PathAlignmentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt, shutting down path alignment.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
