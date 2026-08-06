import csv
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy


def rigid_alignment(source, target):
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    return rotation, target_center - rotation @ source_center


class EurocP3AblationVisualization(Node):
    def __init__(self):
        super().__init__('euroc_p3_ablation_visualization')
        gt_path = self.path_parameter('files.gt')
        times_path = self.path_parameter('files.times')
        camera_csv = self.path_parameter('files.camera_csv')
        b1_path = self.path_parameter('files.b1')
        result_root = self.path_parameter('files.result_root')
        end_index = int(self.declare_parameter('comparison.end_index', -1).value)

        matrices = np.loadtxt(gt_path).reshape((-1, 3, 4))
        self.gt = matrices[:, :, 3]
        self.times = np.loadtxt(times_path).reshape(-1)
        if end_index >= 0:
            self.gt = self.gt[:end_index + 1]
            self.times = self.times[:end_index + 1]

        trajectories = {}
        if b1_path.is_file():
            camera_start = self.first_camera_timestamp(camera_csv)
            samples = self.load_timestamped_positions(b1_path, camera_start)
            trajectories['b1'] = self.match_and_align(samples, 'B1')
        for variant in ('p3_a1', 'p3_a2', 'p3_a3', 'p3_a4'):
            file_id = variant.upper().replace('_', '-')
            trajectory = result_root / f'{file_id}_vio.csv'
            anchor = result_root / f'{file_id}_anchor.csv'
            if not trajectory.is_file() or not anchor.is_file():
                self.get_logger().warning(f'Skipping {file_id}; result is missing')
                continue
            replay_start = self.first_anchor_timestamp(anchor)
            samples = self.load_timestamped_positions(trajectory, replay_start)
            trajectories[variant] = self.match_and_align(samples, file_id)

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        topics = {
            'gt': '/kitti/ground_truth_path',
            'b1': '/model_matrix/b1/path',
            'p3_a1': '/model_matrix/p3_a1/path',
            'p3_a2': '/model_matrix/p3_a2/path',
            'p3_a3': '/model_matrix/p3_a3/path',
            'p3_a4': '/model_matrix/p3_a4/path',
        }
        self.publishers = {
            name: self.create_publisher(PathMsg, topic, qos)
            for name, topic in topics.items()
            if name == 'gt' or name in trajectories
        }
        self.trajectories = trajectories
        self.timer = self.create_timer(1.0, self.publish_paths)
        counts = ', '.join(f'{key.upper()}={len(value)}' for key, value in trajectories.items())
        self.get_logger().info(f'EuRoC P3 ablation ready: GT={len(self.gt)}, {counts}')

    def path_parameter(self, name):
        return Path(self.declare_parameter(name, '').value).expanduser()

    @staticmethod
    def first_camera_timestamp(path):
        with path.open('r', encoding='utf-8') as csv_file:
            for row in csv.reader(line for line in csv_file if not line.startswith('#')):
                if row:
                    return int(row[0]) * 1.0e-9
        raise RuntimeError(f'No camera timestamp in {path}')

    @staticmethod
    def first_anchor_timestamp(path):
        with path.open('r', encoding='utf-8') as csv_file:
            for row in csv.DictReader(csv_file):
                if row.get('frame_stamp_ns'):
                    return int(row['frame_stamp_ns']) * 1.0e-9
        raise RuntimeError(f'No anchor timestamp in {path}')

    @staticmethod
    def load_timestamped_positions(path, time_origin):
        samples = []
        with path.open('r', encoding='utf-8') as csv_file:
            for row in csv.reader(csv_file):
                try:
                    samples.append((
                        float(row[0]) - time_origin,
                        np.asarray(row[1:4], dtype=np.float64),
                    ))
                except (IndexError, TypeError, ValueError):
                    continue
        timestamps = np.asarray([timestamp for timestamp, _ in samples])
        if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0.0):
            raise RuntimeError(f'timestamps are not strictly increasing in {path}')
        if len(samples) > 1:
            positions = np.asarray([position for _, position in samples])
            max_step = float(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
            if max_step > 3.0:
                raise RuntimeError(f'{path} contains a {max_step:.2f} m pose jump')
        return samples

    def match_and_align(self, samples, label):
        source, target = [], []
        for timestamp, position in samples:
            insertion = int(np.searchsorted(self.times, timestamp))
            candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(self.times)]
            if not candidates:
                continue
            nearest = min(candidates, key=lambda i: abs(self.times[i] - timestamp))
            if abs(self.times[nearest] - timestamp) > 0.03:
                continue
            source.append(position)
            target.append(self.gt[nearest])
        if len(source) < 3:
            raise RuntimeError(f'Not enough {label} timestamp pairs: {len(source)}')
        source, target = np.asarray(source), np.asarray(target)
        rotation, translation = rigid_alignment(source, target)
        aligned = (rotation @ source.T).T + translation
        self.get_logger().info(f'{label} aligned with {len(aligned)} poses')
        return aligned

    @staticmethod
    def make_path(positions, stamp):
        message = PathMsg()
        message.header.frame_id = 'world'
        message.header.stamp = stamp
        for position in positions:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = float(position[0])
            pose.pose.position.y = float(position[1])
            pose.pose.position.z = float(position[2])
            pose.pose.orientation.w = 1.0
            message.poses.append(pose)
        return message

    def publish_paths(self):
        stamp = self.get_clock().now().to_msg()
        self.publishers['gt'].publish(self.make_path(self.gt, stamp))
        for name, positions in self.trajectories.items():
            self.publishers[name].publish(self.make_path(positions, stamp))


def main(args=None):
    rclpy.init(args=args)
    node = EurocP3AblationVisualization()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
