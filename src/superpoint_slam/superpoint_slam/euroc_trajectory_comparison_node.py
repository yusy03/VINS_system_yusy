import csv
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation as R_scipy


def nearest_index(timestamps, timestamp, max_time_diff):
    index = int(np.searchsorted(timestamps, timestamp))
    candidates = [i for i in (index - 1, index) if 0 <= i < len(timestamps)]
    if not candidates:
        return None
    best = min(candidates, key=lambda i: abs(timestamps[i] - timestamp))
    return best if abs(timestamps[best] - timestamp) <= max_time_diff else None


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


def apply_alignment(poses, rotation, translation):
    aligned = poses.copy()
    aligned[:, :3, :3] = rotation @ poses[:, :3, :3]
    aligned[:, :3, 3] = (rotation @ poses[:, :3, 3].T).T + translation
    return aligned


class EurocTrajectoryComparisonNode(Node):
    """Publish aligned saved EuRoC GT, Deep VO, and VINS-Fusion trajectories."""

    def __init__(self):
        super().__init__('euroc_trajectory_comparison')
        self.gt_path = Path(self.declare_parameter('files.converted_gt', '').value).expanduser()
        self.times_path = Path(
            self.declare_parameter('files.converted_times', '').value
        ).expanduser()
        self.deep_path = Path(self.declare_parameter('files.deep_csv', '').value).expanduser()
        self.ablation_paths = {
            'frontend_only': Path(self.declare_parameter(
                'files.ablation_frontend_only_csv', ''
            ).value).expanduser(),
            'motion_ba': Path(self.declare_parameter(
                'files.ablation_motion_ba_csv', ''
            ).value).expanduser(),
            'sliding_window_ba': Path(self.declare_parameter(
                'files.ablation_sliding_window_ba_csv', ''
            ).value).expanduser(),
            'full_backend': Path(self.declare_parameter(
                'files.ablation_full_backend_csv', ''
            ).value).expanduser(),
        }
        self.vins_path = Path(self.declare_parameter('files.vins_csv', '').value).expanduser()
        self.vins_timestamp_anchor_path = Path(
            self.declare_parameter('files.vins_timestamp_anchor_csv', '').value
        ).expanduser()
        self.baseline_vins_path = Path(
            self.declare_parameter('files.baseline_vins_csv', '').value
        ).expanduser()
        self.camera_csv_path = Path(
            self.declare_parameter('files.euroc_camera_csv', '').value
        ).expanduser()
        self.vins_relative_to_first = bool(
            self.declare_parameter('files.vins_relative_to_first', False).value
        )
        self.include_ablations = bool(
            self.declare_parameter('visualization.include_ablations', True).value
        )
        self.truncate_gt_to_common_support = bool(
            self.declare_parameter(
                'visualization.truncate_gt_to_common_support', False
            ).value
        )
        self.world_frame = self.declare_parameter('frames.world', 'world').value
        self.max_time_diff = float(self.declare_parameter('alignment.max_time_diff_sec', 0.03).value)
        self.publish_rate_hz = max(0.1, float(self.declare_parameter('publish_rate_hz', 1.0).value))

        self.gt_poses = self.load_kitti_poses(self.gt_path)
        self.gt_times = np.loadtxt(self.times_path, dtype=np.float64).reshape(-1)
        self.deep_poses, self.deep_times = self.load_deep_poses(self.deep_path)
        self.vins_poses, self.vins_times = self.load_vins_poses(self.vins_path)
        if self.vins_relative_to_first:
            if not len(self.vins_times):
                raise RuntimeError(f'No VINS poses in {self.vins_path}')
            timestamp_anchor = (
                self.vins_timestamp_anchor_path
                if self.vins_timestamp_anchor_path.is_file()
                else self.deep_path
            )
            self.vins_times -= self.load_first_deep_timestamp(timestamp_anchor)
        else:
            camera_start = self.load_first_camera_timestamp(self.camera_csv_path)
            self.vins_times -= camera_start

        self.deep_poses = self.align_to_gt(self.deep_poses, self.deep_times, 'Deep VO')
        self.vins_poses = self.align_to_gt(self.vins_poses, self.vins_times, 'VINS-Fusion')
        self.baseline_vins_poses = None
        if self.baseline_vins_path.is_file():
            baseline_poses, baseline_times = self.load_vins_poses(self.baseline_vins_path)
            baseline_times -= self.load_first_camera_timestamp(self.camera_csv_path)
            self.baseline_vins_poses = self.align_to_gt(
                baseline_poses, baseline_times, 'Baseline VINS-Fusion'
            )
        if self.truncate_gt_to_common_support:
            common_end_time = min(self.deep_times[-1], self.vins_times[-1])
            common_count = int(np.searchsorted(
                self.gt_times, common_end_time + self.max_time_diff, side='right'
            ))
            common_count = max(1, min(common_count, len(self.gt_poses)))
            self.gt_poses = self.gt_poses[:common_count]
            self.gt_times = self.gt_times[:common_count]
            self.get_logger().info(
                f'Ground truth truncated to common support: '
                f'{common_count} poses, end={common_end_time:.3f}s'
            )
        self.ablation_poses = {}
        for name, path in self.ablation_paths.items():
            if not self.include_ablations:
                break
            if not path.is_file():
                self.get_logger().warn(f'Skipping missing ablation trajectory: {path}')
                continue
            poses, timestamps = self.load_deep_poses(path)
            self.ablation_poses[name] = self.align_to_gt(
                poses, timestamps, name.replace('_', ' ').title()
            )

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.gt_pub = self.create_publisher(PathMsg, '/kitti/ground_truth_path', qos)
        self.deep_pub = self.create_publisher(PathMsg, '/camera/trajectory', qos)
        self.vins_pub = self.create_publisher(PathMsg, '/model_matrix/p3/path', qos)
        self.baseline_vins_pub = self.create_publisher(
            PathMsg, '/model_matrix/b1/path', qos
        )
        self.ablation_pubs = {
            name: self.create_publisher(PathMsg, f'/ablation/{name}/path', qos)
            for name in self.ablation_poses
        }
        self.timer = self.create_timer(1.0 / self.publish_rate_hz, self.publish_paths)
        self.get_logger().info(
            f'EuRoC trajectories ready: GT={len(self.gt_poses)}, '
            f'Deep={len(self.deep_poses)}, VINS={len(self.vins_poses)}, '
            f'Ablations={list(self.ablation_poses)}'
        )

    @staticmethod
    def load_kitti_poses(path):
        values = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
        poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], len(values), axis=0)
        poses[:, :3, :4] = values
        return poses

    @staticmethod
    def load_first_camera_timestamp(path):
        with open(path, 'r', encoding='utf-8') as csv_file:
            for row in csv.reader(line for line in csv_file if not line.startswith('#')):
                if row:
                    return int(row[0]) * 1.0e-9
        raise RuntimeError(f'No camera timestamps in {path}')

    @staticmethod
    def load_first_deep_timestamp(path):
        with open(path, 'r', encoding='utf-8') as csv_file:
            for row in csv.DictReader(csv_file):
                if row.get('frame_stamp_ns'):
                    return int(row['frame_stamp_ns']) * 1.0e-9
        raise RuntimeError(f'No Deep VO timestamps in {path}')

    @staticmethod
    def make_pose(position, quaternion_xyzw):
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = R_scipy.from_quat(quaternion_xyzw).as_matrix()
        pose[:3, 3] = position
        return pose

    def load_deep_poses(self, path):
        poses = []
        timestamps = []
        first_stamp = None
        with open(path, 'r', encoding='utf-8') as csv_file:
            for row in csv.DictReader(csv_file):
                if not row.get('frame_stamp_ns'):
                    continue
                stamp = int(row['frame_stamp_ns']) * 1.0e-9
                if first_stamp is None:
                    first_stamp = stamp
                if row.get('vio_updated') != '1':
                    continue
                poses.append(self.make_pose(
                    [float(row['pose_x_m']), float(row['pose_y_m']), float(row['pose_z_m'])],
                    [
                        float(row.get('pose_qx') or 0.0),
                        float(row.get('pose_qy') or 0.0),
                        float(row.get('pose_qz') or 0.0),
                        float(row.get('pose_qw') or 1.0),
                    ],
                ))
                timestamps.append(stamp - first_stamp)
        return np.asarray(poses), np.asarray(timestamps)

    def load_vins_poses(self, path):
        poses = []
        timestamps = []
        with open(path, 'r', encoding='utf-8') as csv_file:
            for row in csv.reader(csv_file):
                if len(row) < 8:
                    continue
                poses.append(self.make_pose(
                    [float(row[1]), float(row[2]), float(row[3])],
                    [float(row[5]), float(row[6]), float(row[7]), float(row[4])],
                ))
                timestamps.append(float(row[0]))
        return np.asarray(poses), np.asarray(timestamps)

    def align_to_gt(self, poses, timestamps, label):
        source = []
        target = []
        for pose, timestamp in zip(poses, timestamps):
            index = nearest_index(self.gt_times, timestamp, self.max_time_diff)
            if index is None:
                continue
            source.append(pose[:3, 3])
            target.append(self.gt_poses[index, :3, 3])
        if len(source) < 3:
            raise RuntimeError(f'Not enough timestamp pairs to align {label}: {len(source)}')
        rotation, translation = rigid_alignment(np.asarray(source), np.asarray(target))
        self.get_logger().info(f'{label} aligned with {len(source)} timestamp pairs')
        return apply_alignment(poses, rotation, translation)

    def make_path(self, poses, stamp):
        path = PathMsg()
        path.header.frame_id = self.world_frame
        path.header.stamp = stamp
        for matrix in poses:
            pose = PoseStamped()
            pose.header = path.header
            position = matrix[:3, 3]
            quaternion = R_scipy.from_matrix(matrix[:3, :3]).as_quat()
            pose.pose.position.x = float(position[0])
            pose.pose.position.y = float(position[1])
            pose.pose.position.z = float(position[2])
            pose.pose.orientation.x = float(quaternion[0])
            pose.pose.orientation.y = float(quaternion[1])
            pose.pose.orientation.z = float(quaternion[2])
            pose.pose.orientation.w = float(quaternion[3])
            path.poses.append(pose)
        return path

    def publish_paths(self):
        stamp = self.get_clock().now().to_msg()
        self.gt_pub.publish(self.make_path(self.gt_poses, stamp))
        self.deep_pub.publish(self.make_path(self.deep_poses, stamp))
        self.vins_pub.publish(self.make_path(self.vins_poses, stamp))
        if self.baseline_vins_poses is not None:
            self.baseline_vins_pub.publish(
                self.make_path(self.baseline_vins_poses, stamp)
            )
        for name, poses in self.ablation_poses.items():
            self.ablation_pubs[name].publish(self.make_path(poses, stamp))


def main(args=None):
    rclpy.init(args=args)
    node = EurocTrajectoryComparisonNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
