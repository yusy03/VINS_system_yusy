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
    translation = target_center - rotation @ source_center
    return rotation, translation


class KittiModelMatrixVisualizationNode(Node):
    def __init__(self):
        super().__init__('kitti_model_matrix_visualization')
        self.world_frame = 'world'
        self.gt = self.load_kitti_positions(self.parameter_path('files.gt'))
        comparison_end_index = int(
            self.declare_parameter('comparison.end_index', 2700).value
        )
        if comparison_end_index >= 0:
            self.gt = self.gt[:comparison_end_index + 1]

        trajectories = {}
        self.try_load(
            trajectories, 'b1', self.load_kitti_indexed,
            self.parameter_path('files.b1'),
        )
        for model_id in ('b2', 'p1', 'p2'):
            self.try_load(
                trajectories, model_id, self.load_metrics_indexed,
                self.parameter_path(f'files.{model_id}'),
            )
        self.try_load(
            trajectories, 'p3', self.load_p3_indexed,
            self.parameter_path('files.p3'),
            self.parameter_path('files.p3_anchor'),
        )
        self.aligned = {}
        for name, samples in trajectories.items():
            self.aligned[name] = self.align_positions(samples, name.upper())

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        topics = {
            'gt': '/kitti/ground_truth_path',
            'b1': '/model_matrix/b1/path',
            'b2': '/model_matrix/b2/path',
            'p1': '/model_matrix/p1/path',
            'p2': '/model_matrix/p2/path',
            'p3': '/model_matrix/p3/path',
        }
        self.path_publishers = {
            name: self.create_publisher(PathMsg, topic, qos)
            for name, topic in topics.items()
        }
        self.timer = self.create_timer(1.0, self.publish)
        counts = ', '.join(f'{name.upper()}={len(values)}' for name, values in self.aligned.items())
        self.get_logger().info(f'KITTI model matrix ready: GT={len(self.gt)}, {counts}')

    def parameter_path(self, name):
        return Path(self.declare_parameter(name, '').value).expanduser()

    def try_load(self, trajectories, name, loader, *paths):
        missing = [path for path in paths if not path.is_file() or path.stat().st_size == 0]
        if missing:
            self.get_logger().warning(
                f'Skipping {name.upper()}; missing: {", ".join(str(path) for path in missing)}'
            )
            return
        try:
            trajectories[name] = loader(*paths)
        except Exception as exc:
            self.get_logger().warning(f'Skipping {name.upper()}: {exc}')

    @staticmethod
    def load_kitti_positions(path):
        values = np.loadtxt(path, dtype=np.float64).reshape((-1, 3, 4))
        return values[:, :, 3]

    def load_kitti_indexed(self, path):
        positions = self.load_kitti_positions(path)
        return [(index, position) for index, position in enumerate(positions)]

    @staticmethod
    def load_metrics_indexed(path):
        samples = []
        with path.open('r', encoding='utf-8') as csv_file:
            for row in csv.DictReader(csv_file):
                if row.get('vio_updated') not in ('1', 1):
                    continue
                try:
                    samples.append((
                        int(row['frame_index']),
                        np.array([
                            float(row['pose_x_m']),
                            float(row['pose_y_m']),
                            float(row['pose_z_m']),
                        ], dtype=np.float64),
                    ))
                except (KeyError, TypeError, ValueError):
                    continue
        if not samples:
            raise RuntimeError(f'No trajectory samples in {path}')
        return samples

    @staticmethod
    def load_p3_indexed(vins_path, anchor_path):
        anchor_times = []
        anchor_indices = []
        with anchor_path.open('r', encoding='utf-8') as csv_file:
            for row in csv.DictReader(csv_file):
                if not row.get('frame_stamp_ns'):
                    continue
                anchor_times.append(int(row['frame_stamp_ns']) * 1.0e-9)
                anchor_indices.append(int(row['frame_index']))
        anchor_times = np.asarray(anchor_times, dtype=np.float64)
        if len(anchor_times) > 1 and np.any(np.diff(anchor_times) <= 0.0):
            raise RuntimeError('anchor timestamps are not strictly increasing')

        samples = []
        with vins_path.open('r', encoding='utf-8') as csv_file:
            for row in csv.reader(csv_file):
                if len(row) < 4 or not len(anchor_times):
                    continue
                stamp = float(row[0])
                insertion = int(np.searchsorted(anchor_times, stamp))
                candidates = [
                    index for index in (insertion - 1, insertion)
                    if 0 <= index < len(anchor_times)
                ]
                if not candidates:
                    continue
                nearest = min(candidates, key=lambda index: abs(anchor_times[index] - stamp))
                if abs(anchor_times[nearest] - stamp) > 0.03:
                    continue
                samples.append((anchor_indices[nearest], np.array([
                    float(row[1]), float(row[2]), float(row[3])
                ], dtype=np.float64)))
        if len(samples) > 1:
            positions = np.asarray([position for _, position in samples])
            max_step = float(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
            if max_step > 10.0:
                raise RuntimeError(f'trajectory contains a {max_step:.2f} m pose jump')
        if len(samples) < 0.1 * len(anchor_times):
            raise RuntimeError(
                f'trajectory is incomplete: {len(samples)}/{len(anchor_times)} poses'
            )
        return samples

    def align_positions(self, samples, label, alignment_limit=None):
        valid = [(index, position) for index, position in samples if 0 <= index < len(self.gt)]
        if len(valid) < 3:
            raise RuntimeError(f'Not enough {label} samples: {len(valid)}')
        source = np.asarray([position for _, position in valid])
        target = np.asarray([self.gt[index] for index, _ in valid])
        alignment_source = source[:alignment_limit] if alignment_limit else source
        alignment_target = target[:alignment_limit] if alignment_limit else target
        rotation, translation = rigid_alignment(alignment_source, alignment_target)
        aligned = (rotation @ source.T).T + translation
        self.get_logger().info(
            f'{label} aligned with {len(alignment_source)} GT pairs; '
            f'publishing {len(aligned)} poses'
        )
        return aligned

    def make_path(self, positions, stamp):
        path = PathMsg()
        path.header.frame_id = self.world_frame
        path.header.stamp = stamp
        for position in positions:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(position[0])
            pose.pose.position.y = float(position[1])
            pose.pose.position.z = float(position[2])
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        return path

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        self.path_publishers['gt'].publish(self.make_path(self.gt, stamp))
        for name, positions in self.aligned.items():
            self.path_publishers[name].publish(self.make_path(positions, stamp))


def main(args=None):
    rclpy.init(args=args)
    node = KittiModelMatrixVisualizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
