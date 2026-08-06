# flake8: noqa
import contextlib
import csv
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import message_filters
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation as R_scipy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from superpoint_slam.models.superglue import SuperGlue
from superpoint_slam.models.superpoint import SuperPoint

try:
    from lightglue import LightGlue

    LIGHTGLUE_AVAILABLE = True
except Exception:
    LightGlue = None
    LIGHTGLUE_AVAILABLE = False


@dataclass
class FeatureFrame:
    image: Optional[torch.Tensor]
    keypoints_np: np.ndarray
    descriptors: object
    scores: object = None
    keypoints_torch: Optional[torch.Tensor] = None
    descriptors_torch: Optional[torch.Tensor] = None
    scores_torch: Optional[torch.Tensor] = None
    points_3d: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))


@dataclass
class BackendState:
    name: str
    label: str
    color: Tuple[int, int, int]
    child_frame_id: str
    prev_left: Optional[FeatureFrame] = None
    pose: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    path_msg: Path = field(default_factory=Path)
    frame_index: int = 0
    processed_frames: int = 0
    successful_updates: int = 0
    tracking_lost_count: int = 0
    consecutive_failures: int = 0
    recent_translation_steps: list = field(default_factory=list)
    recent_rotation_steps_deg: list = field(default_factory=list)
    latest_metrics: dict = field(default_factory=dict)
    map_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))


class StereoVoComparison(Node):
    """Visual-only deep feature stereo VO comparison node."""

    def __init__(self):
        super().__init__('stereo_vo_comparison')
        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)

        self.left_topic = self.declare_parameter('topics.left_image', '/left/image_rect').value
        self.right_topic = self.declare_parameter('topics.right_image', '/right/image_rect').value
        self.processing_width = int(self.declare_parameter('processing.image_width', 640).value)
        self.processing_height = int(self.declare_parameter('processing.image_height', 480).value)
        self.frame_stride = max(1, int(self.declare_parameter('processing.frame_stride', 1).value))
        self.sync_queue_size = max(1, int(self.declare_parameter('processing.sync_queue_size', 2).value))
        self.sync_slop = float(self.declare_parameter('processing.sync_slop', 0.02).value)
        self.input_qos_depth = max(1, int(self.declare_parameter('processing.input_qos_depth', 1).value))

        self.fx = float(self.declare_parameter('camera.fx', 476.879585).value)
        self.fy = float(self.declare_parameter('camera.fy', 635.839447).value)
        self.cx = float(self.declare_parameter('camera.cx', 299.403744).value)
        self.cy = float(self.declare_parameter('camera.cy', 231.126867).value)
        self.baseline = float(self.declare_parameter('camera.baseline', 0.122407941).value)
        self.use_camera_info = bool(
            self.declare_parameter('camera.use_camera_info', False).value
        )
        self.left_camera_info_topic = self.declare_parameter(
            'topics.left_camera_info',
            '/left/camera_info',
        ).value
        self.right_camera_info_topic = self.declare_parameter(
            'topics.right_camera_info',
            '/right/camera_info',
        ).value
        self.left_projection = None
        self.right_projection = None
        self.camera_matrix = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.dist_coeffs = np.zeros(4, dtype=np.float64)

        self.enable_deep = bool(self.declare_parameter('methods.enable_deep', True).value)
        self.deep_matcher_requested = str(self.declare_parameter('deep.matcher', 'auto').value).lower()

        self.min_disparity = float(self.declare_parameter('triangulation.min_disparity', 2.0).value)
        self.max_epipolar_error = float(self.declare_parameter('triangulation.max_epipolar_error', 1.5).value)
        self.stereo_ransac_threshold = float(
            self.declare_parameter('ransac.stereo_reproj_threshold_px', 1.5).value
        )
        self.stereo_ransac_confidence = float(self.declare_parameter('ransac.stereo_confidence', 0.99).value)
        self.pnp_reprojection_error = float(
            self.declare_parameter('ransac.pnp_reprojection_error_px', 3.0).value
        )
        self.pnp_iterations = int(self.declare_parameter('ransac.pnp_iterations', 100).value)
        self.pnp_confidence = float(self.declare_parameter('ransac.pnp_confidence', 0.99).value)
        self.min_pnp_correspondences = max(6, int(self.declare_parameter('vo.min_pnp_correspondences', 8).value))
        self.min_pnp_inliers = max(4, int(self.declare_parameter('vo.min_pnp_inliers', 12).value))
        self.max_translation_per_frame = float(
            self.declare_parameter('vo.max_translation_per_frame_m', 0.15).value
        )
        self.max_rotation_per_frame_deg = float(
            self.declare_parameter('vo.max_rotation_per_frame_deg', 10.0).value
        )
        self.stability_window = max(2, int(self.declare_parameter('vo.stability_window', 30).value))

        self.world_frame_id = self.declare_parameter('output.world_frame_id', 'world').value
        self.convert_optical_to_ros = bool(
            self.declare_parameter('output.convert_optical_to_ros', False).value
        )
        self.ros_from_optical = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ], dtype=np.float64)
        self.publish_tf = bool(self.declare_parameter('output.publish_tf', True).value)
        self.publish_match_images = bool(self.declare_parameter('output.publish_match_images', True).value)
        self.publish_dashboard = bool(self.declare_parameter('output.publish_dashboard', True).value)
        self.publish_point_clouds = bool(self.declare_parameter('output.publish_point_clouds', True).value)
        self.publish_map_points = bool(self.declare_parameter('output.publish_map_points', True).value)
        self.max_map_points = max(100, int(self.declare_parameter('point_cloud.max_map_points', 20000).value))
        self.max_cloud_depth_m = max(0.0, float(self.declare_parameter('point_cloud.max_depth_m', 80.0).value))

        self.metrics_enabled = bool(self.declare_parameter('metrics.enable_csv', True).value)
        self.metrics_csv_path = self.declare_parameter('metrics.csv_path', '').value
        self.metrics_flush_every = max(1, int(self.declare_parameter('metrics.flush_every', 10).value))
        self.metrics_file = None
        self.metrics_writer = None
        self.metrics_rows_since_flush = 0

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.superpoint = None
        self.superglue = None
        self.lightglue = None
        self.superglue_config = None
        self.deep_matcher_name = ''
        if self.enable_deep:
            self.get_logger().info(f'Deep backend device: {self.device}')
            if self.device.type == 'cuda':
                torch.backends.cudnn.benchmark = True
                if hasattr(torch, 'set_float32_matmul_precision'):
                    torch.set_float32_matmul_precision('high')

            sp_config = {
                'nms_radius': int(self.declare_parameter('superpoint.nms_radius', 4).value),
                'keypoint_threshold': float(
                    self.declare_parameter('superpoint.keypoint_threshold', 0.005).value
                ),
                'max_keypoints': int(self.declare_parameter('superpoint.max_keypoints', 384).value),
            }
            self.superpoint = SuperPoint(sp_config).to(self.device).eval()

            if self.deep_matcher_requested in ('auto', 'lightglue') and LIGHTGLUE_AVAILABLE:
                try:
                    self.lightglue = LightGlue(features='superpoint').to(self.device).eval()
                    self.deep_matcher_name = 'lightglue'
                except Exception as exc:
                    self.get_logger().warn(f'LightGlue init failed, falling back to SuperGlue: {exc}')

            if self.lightglue is None:
                if self.deep_matcher_requested == 'lightglue':
                    self.get_logger().warn('LightGlue is not installed; using SuperGlue as the deep matcher.')
                self.superglue_config = {
                    'weights': str(self.declare_parameter('superglue.weights', 'indoor').value),
                    'sinkhorn_iterations': int(
                        self.declare_parameter('superglue.sinkhorn_iterations', 10).value
                    ),
                    'match_threshold': float(
                        self.declare_parameter('superglue.match_threshold', 0.15).value
                    ),
                }
                self.superglue = SuperGlue(self.superglue_config).to(self.device).eval()
                self.deep_matcher_name = 'superglue'
            else:
                self.superglue_config = {
                    'weights': str(self.declare_parameter('superglue.weights', 'indoor').value),
                    'sinkhorn_iterations': int(
                        self.declare_parameter('superglue.sinkhorn_iterations', 10).value
                    ),
                    'match_threshold': float(
                        self.declare_parameter('superglue.match_threshold', 0.15).value
                    ),
                }

        self.backends: Dict[str, BackendState] = {}
        if self.enable_deep:
            label = 'SuperPoint/LightGlue' if self.deep_matcher_name == 'lightglue' else 'SuperPoint/SuperGlue'
            self.backends['deep'] = BackendState('deep', label, (80, 220, 120), 'deep_camera_frame')
        for state in self.backends.values():
            state.path_msg.header.frame_id = self.world_frame_id

        self.status_pub = self.create_publisher(String, '/vo_compare/status', 1)
        self.dashboard_pub = self.create_publisher(Image, '/vo_compare/dashboard', 1)
        self.path_pubs = {
            name: self.create_publisher(Path, f'/vo_compare/{name}/trajectory', 1)
            for name in self.backends
        }
        self.odom_pubs = {
            name: self.create_publisher(Odometry, f'/vo_compare/{name}/odometry', 1)
            for name in self.backends
        }
        self.legacy_odom_pub = self.create_publisher(Odometry, '/camera/odometry', 1)
        self.legacy_trajectory_pub = self.create_publisher(Path, '/camera/trajectory', 1)
        self.match_pubs = {
            name: self.create_publisher(Image, f'/vo_compare/{name}/stereo_matches', 1)
            for name in self.backends
        }
        self.point_cloud_pubs = {
            name: self.create_publisher(PointCloud2, f'/vo_compare/{name}/point_cloud', 1)
            for name in self.backends
        }
        self.map_point_cloud_pubs = {
            name: self.create_publisher(PointCloud2, f'/vo_compare/{name}/map_points', 1)
            for name in self.backends
        }
        self.legacy_point_cloud_pub = self.create_publisher(
            PointCloud2,
            '/camera/point_cloud',
            1,
        )
        self.tf_timer = (
            self.create_timer(0.1, self.publish_current_transforms)
            if self.publish_tf
            else None
        )

        self._init_metrics_logger()

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=self.input_qos_depth,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.left_sub = message_filters.Subscriber(self, Image, self.left_topic, qos_profile=image_qos)
        self.right_sub = message_filters.Subscriber(self, Image, self.right_topic, qos_profile=image_qos)
        self.left_info_sub = None
        self.right_info_sub = None
        if self.use_camera_info:
            self.left_info_sub = self.create_subscription(
                CameraInfo,
                self.left_camera_info_topic,
                self.left_camera_info_callback,
                10,
            )
            self.right_info_sub = self.create_subscription(
                CameraInfo,
                self.right_camera_info_topic,
                self.right_camera_info_callback,
                10,
            )
            self.get_logger().info(
                'CameraInfo auto calibration enabled: '
                f'left={self.left_camera_info_topic}, '
                f'right={self.right_camera_info_topic}'
            )
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.left_sub, self.right_sub],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop,
        )
        self.ts.registerCallback(self.stereo_callback)

        self.received_frames = 0
        self.get_logger().info(
            'Stereo VO comparison ready: '
            f'left={self.left_topic}, right={self.right_topic}, '
            f'visual_only=true, backends={list(self.backends.keys())}'
        )

    def left_camera_info_callback(self, msg):
        self.left_projection = np.array(msg.p, dtype=np.float64).reshape((3, 4))
        self.update_camera_model_from_info()

    def right_camera_info_callback(self, msg):
        self.right_projection = np.array(msg.p, dtype=np.float64).reshape((3, 4))
        self.update_camera_model_from_info()

    def update_camera_model_from_info(self):
        if self.left_projection is None or self.right_projection is None:
            return

        p_left = self.left_projection
        p_right = self.right_projection
        fx = float(p_left[0, 0])
        fy = float(p_left[1, 1])
        if abs(fx) < 1.0e-9 or abs(fy) < 1.0e-9:
            return

        baseline = abs(float(p_left[0, 3] - p_right[0, 3]) / fx)
        if baseline <= 1.0e-9:
            return

        changed = (
            abs(self.fx - fx) > 1.0e-6
            or abs(self.fy - fy) > 1.0e-6
            or abs(self.cx - float(p_left[0, 2])) > 1.0e-6
            or abs(self.cy - float(p_left[1, 2])) > 1.0e-6
            or abs(self.baseline - baseline) > 1.0e-9
        )

        self.fx = fx
        self.fy = fy
        self.cx = float(p_left[0, 2])
        self.cy = float(p_left[1, 2])
        self.baseline = baseline
        self.camera_matrix = np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if changed:
            self.get_logger().info(
                'Updated camera model from CameraInfo: '
                f'fx={self.fx:.3f}, fy={self.fy:.3f}, '
                f'cx={self.cx:.3f}, cy={self.cy:.3f}, '
                f'baseline={self.baseline:.6f}m'
            )

    def _init_metrics_logger(self):
        if not self.metrics_enabled:
            return

        if not self.metrics_csv_path:
            filename = f"stereo_vo_comparison_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            self.metrics_csv_path = os.path.join(os.path.expanduser('~'), '.ros', filename)
        self.metrics_csv_path = os.path.expanduser(self.metrics_csv_path)
        metrics_dir = os.path.dirname(self.metrics_csv_path)
        if metrics_dir:
            os.makedirs(metrics_dir, exist_ok=True)

        self.metrics_fields = [
            'wall_time_ns',
            'frame_stamp_ns',
            'backend',
            'backend_label',
            'processed_frames',
            'processing_time_ms',
            'fps',
            'keypoints_left',
            'keypoints_right',
            'stereo_matches',
            'stereo_ransac_inliers',
            'stereo_inlier_ratio',
            'stereo_epipolar_error_px',
            'valid_depth_points',
            'depth_median_m',
            'temporal_matches',
            'pnp_correspondences',
            'pnp_inliers',
            'pnp_inlier_ratio',
            'pnp_reprojection_error_px',
            'tracking_lost',
            'pose_updated',
            'consecutive_failures',
            'translation_step_m',
            'rotation_step_deg',
            'trajectory_jitter_m',
            'rotation_jitter_deg',
            'pose_tx',
            'pose_ty',
            'pose_tz',
            'pose_qx',
            'pose_qy',
            'pose_qz',
            'pose_qw',
        ]
        file_exists = os.path.exists(self.metrics_csv_path)
        self.metrics_file = open(self.metrics_csv_path, 'a', newline='')
        self.metrics_writer = csv.DictWriter(self.metrics_file, fieldnames=self.metrics_fields)
        if not file_exists or os.path.getsize(self.metrics_csv_path) == 0:
            self.metrics_writer.writeheader()
            self.metrics_file.flush()
        self.get_logger().info(f'Comparison metrics CSV: {self.metrics_csv_path}')

    def destroy_node(self):
        if self.metrics_file is not None:
            self.metrics_file.flush()
            self.metrics_file.close()
            self.metrics_file = None
        super().destroy_node()

    def _write_metrics_row(self, row):
        if self.metrics_writer is None:
            return
        self.metrics_writer.writerow(row)
        self.metrics_rows_since_flush += 1
        if self.metrics_rows_since_flush >= self.metrics_flush_every:
            self.metrics_file.flush()
            self.metrics_rows_since_flush = 0

    def stereo_callback(self, left_msg, right_msg):
        self.received_frames += 1
        if self.frame_stride > 1 and (self.received_frames - 1) % self.frame_stride != 0:
            return

        try:
            left_cv = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding='mono8')
            right_cv = self.bridge.imgmsg_to_cv2(right_msg, desired_encoding='mono8')
            left_cv, right_cv = self.resize_pair(left_cv, right_cv)
        except Exception as exc:
            self.get_logger().error(f'Image conversion failed: {exc}')
            return

        all_metrics = {}
        for name, state in self.backends.items():
            try:
                metrics = self.process_backend(name, state, left_cv, right_cv, left_msg.header)
                all_metrics[name] = metrics
                self._write_metrics_row(metrics)
            except Exception as exc:
                self.get_logger().error(f'{state.label} processing failed: {exc}')

        if all_metrics:
            self.publish_status(all_metrics)
            if self.publish_dashboard:
                self.publish_dashboard_image(all_metrics, left_msg.header)

    def resize_pair(self, left_cv, right_cv):
        if self.processing_width <= 0 or self.processing_height <= 0:
            return left_cv, right_cv

        target_size = (self.processing_width, self.processing_height)
        if left_cv.shape[1::-1] != target_size:
            left_cv = cv2.resize(left_cv, target_size, interpolation=cv2.INTER_AREA)
        if right_cv.shape[1::-1] != target_size:
            right_cv = cv2.resize(right_cv, target_size, interpolation=cv2.INTER_AREA)
        return left_cv, right_cv

    def process_backend(self, name, state, left_cv, right_cv, header):
        start = time.perf_counter()
        stamp_ns = rclpy.time.Time.from_msg(header.stamp).nanoseconds

        left_features, right_features = self.extract_feature_pair(name, left_cv, right_cv)
        stereo_matches = self.match_features(
            name,
            left_features,
            right_features,
            stereo=True,
        )
        stereo_info = self.verify_stereo_and_triangulate(left_features, right_features, stereo_matches)
        left_features.points_3d = stereo_info['points_3d']

        if self.publish_match_images:
            self.publish_match_image(name, left_cv, right_cv, left_features, right_features, stereo_matches, stereo_info, header)

        temporal_info = {
            'temporal_matches': 0,
            'pnp_correspondences': 0,
            'pnp_inliers': 0,
            'pnp_inlier_ratio': 0.0,
            'pnp_reprojection_error_px': '',
            'relative_pose': None,
            'tracking_lost': False,
            'pose_updated': False,
            'translation_step_m': 0.0,
            'rotation_step_deg': 0.0,
        }

        if state.prev_left is not None:
            temporal_matches = self.match_features(
                name,
                state.prev_left,
                left_features,
                stereo=False,
            )
            temporal_info = self.estimate_temporal_pose(state.prev_left, left_features, temporal_matches)
            tracking_lost = (
                temporal_info['relative_pose'] is None
                or temporal_info['pnp_inliers'] < self.min_pnp_inliers
            )
            if not tracking_lost:
                tracking_lost, gate_reason = self.motion_gate(temporal_info)
                if tracking_lost:
                    temporal_info['tracking_lost_reason'] = gate_reason

            temporal_info['tracking_lost'] = tracking_lost
            if tracking_lost:
                state.tracking_lost_count += 1
                state.consecutive_failures += 1
            else:
                self.apply_pose_update(state, temporal_info['relative_pose'])
                state.successful_updates += 1
                state.consecutive_failures = 0
                temporal_info['pose_updated'] = True
                self.publish_odometry_and_path(name, state, header)

        if self.publish_point_clouds:
            self.publish_point_cloud(name, state, left_features.points_3d, header.stamp)
        if self.publish_map_points:
            self.publish_accumulated_map(name, state, left_features.points_3d, header.stamp)

        state.prev_left = left_features
        state.processed_frames += 1

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        fps = 1000.0 / elapsed_ms if elapsed_ms > 1.0e-6 else 0.0
        trajectory_jitter, rotation_jitter = self.update_stability(state, temporal_info)
        rotation, translation = self.output_pose_parts(state)
        quat = R_scipy.from_matrix(rotation).as_quat()

        row = {
            'wall_time_ns': self.get_clock().now().nanoseconds,
            'frame_stamp_ns': stamp_ns,
            'backend': name,
            'backend_label': state.label,
            'processed_frames': state.processed_frames,
            'processing_time_ms': elapsed_ms,
            'fps': fps,
            'keypoints_left': int(left_features.keypoints_np.shape[0]),
            'keypoints_right': int(right_features.keypoints_np.shape[0]),
            'stereo_matches': int(stereo_info['stereo_matches']),
            'stereo_ransac_inliers': int(stereo_info['stereo_ransac_inliers']),
            'stereo_inlier_ratio': float(stereo_info['stereo_inlier_ratio']),
            'stereo_epipolar_error_px': stereo_info['stereo_epipolar_error_px'],
            'valid_depth_points': int(stereo_info['valid_depth_points']),
            'depth_median_m': stereo_info['depth_median_m'],
            'temporal_matches': int(temporal_info['temporal_matches']),
            'pnp_correspondences': int(temporal_info['pnp_correspondences']),
            'pnp_inliers': int(temporal_info['pnp_inliers']),
            'pnp_inlier_ratio': float(temporal_info['pnp_inlier_ratio']),
            'pnp_reprojection_error_px': temporal_info['pnp_reprojection_error_px'],
            'tracking_lost': int(temporal_info['tracking_lost']),
            'pose_updated': int(temporal_info['pose_updated']),
            'consecutive_failures': state.consecutive_failures,
            'translation_step_m': float(temporal_info['translation_step_m']),
            'rotation_step_deg': float(temporal_info['rotation_step_deg']),
            'trajectory_jitter_m': trajectory_jitter,
            'rotation_jitter_deg': rotation_jitter,
            'pose_tx': float(translation[0]),
            'pose_ty': float(translation[1]),
            'pose_tz': float(translation[2]),
            'pose_qx': float(quat[0]),
            'pose_qy': float(quat[1]),
            'pose_qz': float(quat[2]),
            'pose_qw': float(quat[3]),
        }
        state.latest_metrics = row
        return row

    def extract_feature_pair(self, name, left_cv, right_cv):
        return self.extract_deep_pair(left_cv, right_cv)

    def extract_deep_pair(self, left_cv, right_cv):
        left_tensor = self.image_to_tensor(left_cv)
        right_tensor = self.image_to_tensor(right_cv)
        autocast_ctx = (
            torch.autocast(device_type='cuda')
            if self.device.type == 'cuda'
            else contextlib.nullcontext()
        )

        with torch.no_grad(), autocast_ctx:
            batch = torch.cat((left_tensor, right_tensor), dim=0)
            pred = self.superpoint({'image': batch})

        left = self.pack_deep_features(left_tensor, pred, 0)
        right = self.pack_deep_features(right_tensor, pred, 1)
        return left, right

    def image_to_tensor(self, gray):
        tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
        return tensor.to(self.device, non_blocking=True).float() / 255.0

    def pack_deep_features(self, image_tensor, pred, index):
        keypoints = pred['keypoints'][index].detach()
        descriptors = pred['descriptors'][index].detach()
        scores = pred['scores'][index].detach()
        keypoints_b = keypoints.unsqueeze(0)
        descriptors_b = descriptors.unsqueeze(0)
        scores_b = scores.unsqueeze(0)
        return FeatureFrame(
            image=image_tensor,
            keypoints_np=keypoints.float().cpu().numpy().astype(np.float32),
            descriptors=descriptors_b,
            scores=scores_b,
            keypoints_torch=keypoints_b,
            descriptors_torch=descriptors_b,
            scores_torch=scores_b,
            points_3d=np.full((keypoints.shape[0], 3), np.nan, dtype=np.float32),
        )

    def match_features(self, name, left_features, right_features, stereo=False):
        return self.match_deep(left_features, right_features)

    def match_deep(self, left_features, right_features):
        if left_features.keypoints_np.shape[0] == 0 or right_features.keypoints_np.shape[0] == 0:
            return np.full(left_features.keypoints_np.shape[0], -1, dtype=np.int32)

        if self.deep_matcher_name == 'lightglue' and self.lightglue is not None:
            try:
                return self.match_lightglue(left_features, right_features)
            except Exception as exc:
                self.get_logger().warn(
                    f'LightGlue match failed, falling back to SuperGlue: {exc}',
                    throttle_duration_sec=5.0,
                )

        self.ensure_superglue()
        return self.match_superglue(left_features, right_features)

    def ensure_superglue(self):
        if self.superglue is not None:
            return
        self.superglue = SuperGlue(self.superglue_config).to(self.device).eval()

    def match_superglue(self, left_features, right_features):
        data = {
            'image0': left_features.image,
            'image1': right_features.image,
            'keypoints0': left_features.keypoints_torch,
            'keypoints1': right_features.keypoints_torch,
            'descriptors0': left_features.descriptors_torch,
            'descriptors1': right_features.descriptors_torch,
            'scores0': left_features.scores_torch,
            'scores1': right_features.scores_torch,
        }
        with torch.no_grad():
            pred = self.superglue(data)
        return pred['matches0'][0].detach().cpu().numpy().astype(np.int32)

    def match_lightglue(self, left_features, right_features):
        data = {
            'image0': self.lightglue_features(left_features),
            'image1': self.lightglue_features(right_features),
        }
        with torch.no_grad():
            pred = self.lightglue(data)

        n0 = left_features.keypoints_np.shape[0]
        matches0 = np.full(n0, -1, dtype=np.int32)
        if 'matches0' in pred:
            candidate = pred['matches0']
            if isinstance(candidate, (list, tuple)):
                candidate = candidate[0]
            if candidate.ndim > 1:
                candidate = candidate[0]
            return candidate.detach().cpu().numpy().astype(np.int32)

        matches = pred.get('matches')
        if matches is None and 'matches01' in pred:
            matches = pred['matches01'].get('matches')
        if matches is None:
            return matches0
        if isinstance(matches, (list, tuple)):
            matches = matches[0]
        if matches.ndim == 3:
            matches = matches[0]
        matches_np = matches.detach().cpu().numpy().astype(np.int32)
        if matches_np.size > 0:
            matches0[matches_np[:, 0]] = matches_np[:, 1]
        return matches0

    def lightglue_features(self, features):
        descriptors = features.descriptors_torch[0]
        if descriptors.ndim == 2 and descriptors.shape[0] in (128, 256):
            descriptors = descriptors.transpose(0, 1)
        _, _, height, width = features.image.shape
        return {
            'keypoints': features.keypoints_torch,
            'descriptors': descriptors.unsqueeze(0),
            'scores': features.scores_torch,
            'image_size': torch.tensor(
                [[width, height]],
                dtype=torch.float32,
                device=self.device,
            ),
        }

    def verify_stereo_and_triangulate(self, left_features, right_features, matches0):
        points_3d = np.full((left_features.keypoints_np.shape[0], 3), np.nan, dtype=np.float32)
        valid = matches0 > -1
        stereo_matches = int(np.sum(valid))
        if stereo_matches == 0:
            return self.empty_stereo_info(points_3d)

        match_indices_left = np.where(valid)[0]
        left_pts = left_features.keypoints_np[match_indices_left]
        right_pts = right_features.keypoints_np[matches0[valid]]

        ransac_mask = np.zeros(stereo_matches, dtype=bool)
        if stereo_matches >= 8:
            _, mask = cv2.findFundamentalMat(
                left_pts,
                right_pts,
                cv2.FM_RANSAC,
                self.stereo_ransac_threshold,
                self.stereo_ransac_confidence,
            )
            if mask is not None:
                ransac_mask = mask.reshape(-1).astype(bool)

        vertical_errors = np.abs(left_pts[:, 1] - right_pts[:, 1])
        disparities = left_pts[:, 0] - right_pts[:, 0]
        valid_depth = (
            ransac_mask
            & (disparities > self.min_disparity)
            & (vertical_errors <= self.max_epipolar_error)
        )

        if np.any(valid_depth):
            z = self.fx * self.baseline / disparities[valid_depth]
            x = (left_pts[valid_depth, 0] - self.cx) * z / self.fx
            y = (left_pts[valid_depth, 1] - self.cy) * z / self.fy
            source_indices = match_indices_left[valid_depth]
            points_3d[source_indices] = np.column_stack((x, y, z)).astype(np.float32)

        stereo_ransac_inliers = int(np.sum(ransac_mask))
        epipolar_error = ''
        if stereo_ransac_inliers > 0:
            epipolar_error = float(np.median(vertical_errors[ransac_mask]))

        depth_median = ''
        valid_depth_points = int(np.sum(valid_depth))
        if valid_depth_points > 0:
            depth_median = float(np.median(points_3d[~np.isnan(points_3d[:, 2]), 2]))

        return {
            'points_3d': points_3d,
            'stereo_matches': stereo_matches,
            'stereo_ransac_inliers': stereo_ransac_inliers,
            'stereo_inlier_ratio': stereo_ransac_inliers / max(1, stereo_matches),
            'stereo_epipolar_error_px': epipolar_error,
            'valid_depth_points': valid_depth_points,
            'depth_median_m': depth_median,
            'ransac_mask': ransac_mask,
            'match_indices_left': match_indices_left,
        }

    def empty_stereo_info(self, points_3d):
        return {
            'points_3d': points_3d,
            'stereo_matches': 0,
            'stereo_ransac_inliers': 0,
            'stereo_inlier_ratio': 0.0,
            'stereo_epipolar_error_px': '',
            'valid_depth_points': 0,
            'depth_median_m': '',
            'ransac_mask': np.empty(0, dtype=bool),
            'match_indices_left': np.empty(0, dtype=np.int32),
        }

    def estimate_temporal_pose(self, prev_left, curr_left, temporal_matches):
        valid = temporal_matches > -1
        temporal_count = int(np.sum(valid))
        info = {
            'temporal_matches': temporal_count,
            'pnp_correspondences': 0,
            'pnp_inliers': 0,
            'pnp_inlier_ratio': 0.0,
            'pnp_reprojection_error_px': '',
            'relative_pose': None,
            'tracking_lost': False,
            'pose_updated': False,
            'translation_step_m': 0.0,
            'rotation_step_deg': 0.0,
        }
        if temporal_count < self.min_pnp_correspondences:
            return info

        prev_indices = np.where(valid)[0]
        prev_3d = prev_left.points_3d[prev_indices]
        curr_2d = curr_left.keypoints_np[temporal_matches[valid]]
        finite_mask = np.isfinite(prev_3d).all(axis=1)
        obj_pts = prev_3d[finite_mask].astype(np.float64)
        img_pts = curr_2d[finite_mask].astype(np.float64)
        info['pnp_correspondences'] = int(obj_pts.shape[0])

        if obj_pts.shape[0] < self.min_pnp_correspondences:
            return info

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            self.camera_matrix,
            self.dist_coeffs,
            iterationsCount=self.pnp_iterations,
            reprojectionError=self.pnp_reprojection_error,
            confidence=self.pnp_confidence,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success or inliers is None:
            return info

        inlier_indices = inliers.reshape(-1)
        info['pnp_inliers'] = int(inlier_indices.shape[0])
        info['pnp_inlier_ratio'] = info['pnp_inliers'] / max(1, obj_pts.shape[0])

        projected, _ = cv2.projectPoints(
            obj_pts[inlier_indices],
            rvec,
            tvec,
            self.camera_matrix,
            self.dist_coeffs,
        )
        errors = np.linalg.norm(projected.reshape(-1, 2) - img_pts[inlier_indices], axis=1)
        info['pnp_reprojection_error_px'] = float(np.mean(errors)) if errors.size > 0 else ''

        r_current_prev, _ = cv2.Rodrigues(rvec)
        t_current_prev = tvec.reshape(3)
        r_prev_current = r_current_prev.T
        t_prev_current = -r_prev_current @ t_current_prev

        relative = np.eye(4, dtype=np.float64)
        relative[:3, :3] = r_prev_current
        relative[:3, 3] = t_prev_current
        info['relative_pose'] = relative
        info['translation_step_m'] = float(np.linalg.norm(t_prev_current))
        info['rotation_step_deg'] = float(np.degrees(R_scipy.from_matrix(r_prev_current).magnitude()))
        return info

    def motion_gate(self, temporal_info):
        translation = temporal_info['translation_step_m']
        rotation_deg = temporal_info['rotation_step_deg']
        if self.max_translation_per_frame > 0.0 and translation > self.max_translation_per_frame:
            return True, 'translation_jump'
        if self.max_rotation_per_frame_deg > 0.0 and rotation_deg > self.max_rotation_per_frame_deg:
            return True, 'rotation_jump'
        return False, ''

    def apply_pose_update(self, state, relative_pose):
        state.pose = state.pose @ relative_pose

    def update_stability(self, state, temporal_info):
        if temporal_info['pose_updated']:
            state.recent_translation_steps.append(float(temporal_info['translation_step_m']))
            state.recent_rotation_steps_deg.append(float(temporal_info['rotation_step_deg']))
            state.recent_translation_steps = state.recent_translation_steps[-self.stability_window:]
            state.recent_rotation_steps_deg = state.recent_rotation_steps_deg[-self.stability_window:]

        translation_jitter = (
            float(np.std(state.recent_translation_steps))
            if len(state.recent_translation_steps) >= 2
            else 0.0
        )
        rotation_jitter = (
            float(np.std(state.recent_rotation_steps_deg))
            if len(state.recent_rotation_steps_deg) >= 2
            else 0.0
        )
        return translation_jitter, rotation_jitter

    def publish_odometry_and_path(self, name, state, header):
        odom = Odometry()
        odom.header.stamp = header.stamp
        odom.header.frame_id = self.world_frame_id
        odom.child_frame_id = state.child_frame_id

        rotation = state.pose[:3, :3]
        translation = state.pose[:3, 3]
        if self.convert_optical_to_ros:
            rotation = self.ros_from_optical @ rotation @ self.ros_from_optical.T
            translation = self.ros_from_optical @ translation

        quat = R_scipy.from_matrix(rotation).as_quat()
        odom.pose.pose.position.x = float(translation[0])
        odom.pose.pose.position.y = float(translation[1])
        odom.pose.pose.position.z = float(translation[2])
        odom.pose.pose.orientation.x = float(quat[0])
        odom.pose.pose.orientation.y = float(quat[1])
        odom.pose.pose.orientation.z = float(quat[2])
        odom.pose.pose.orientation.w = float(quat[3])
        self.odom_pubs[name].publish(odom)

        pose = PoseStamped()
        pose.header = odom.header
        pose.pose = odom.pose.pose
        state.path_msg.header = odom.header
        state.path_msg.poses.append(pose)
        self.path_pubs[name].publish(state.path_msg)

        if name == 'deep':
            self.legacy_odom_pub.publish(odom)
            self.legacy_trajectory_pub.publish(state.path_msg)

        if self.publish_tf:
            self.publish_backend_transform(state, odom.header.stamp)

    def publish_current_transforms(self):
        stamp = self.get_clock().now().to_msg()
        for state in self.backends.values():
            self.publish_backend_transform(state, stamp)

    def publish_backend_transform(self, state, stamp):
        rotation = state.pose[:3, :3]
        translation = state.pose[:3, 3]
        if self.convert_optical_to_ros:
            rotation = self.ros_from_optical @ rotation @ self.ros_from_optical.T
            translation = self.ros_from_optical @ translation

        quat = R_scipy.from_matrix(rotation).as_quat()
        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = self.world_frame_id
        transform.child_frame_id = state.child_frame_id
        transform.transform.translation.x = float(translation[0])
        transform.transform.translation.y = float(translation[1])
        transform.transform.translation.z = float(translation[2])
        transform.transform.rotation.x = float(quat[0])
        transform.transform.rotation.y = float(quat[1])
        transform.transform.rotation.z = float(quat[2])
        transform.transform.rotation.w = float(quat[3])
        self.tf_broadcaster.sendTransform(transform)

    def publish_match_image(self, name, left_cv, right_cv, left_features, right_features, matches0, stereo_info, header):
        pub = self.match_pubs[name]
        if pub.get_subscription_count() == 0:
            return

        output = np.hstack((left_cv, right_cv))
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
        width = left_cv.shape[1]
        valid = matches0 > -1
        match_indices = np.where(valid)[0]
        right_indices = matches0[valid]
        ransac_lookup = {}
        for local_idx, left_idx in enumerate(stereo_info['match_indices_left']):
            ransac_lookup[int(left_idx)] = bool(stereo_info['ransac_mask'][local_idx])

        for left_idx, right_idx in zip(match_indices, right_indices):
            p0 = left_features.keypoints_np[left_idx]
            p1 = right_features.keypoints_np[right_idx]
            inlier = ransac_lookup.get(int(left_idx), False)
            color = (0, 220, 0) if inlier else (0, 0, 220)
            pt0 = (int(round(p0[0])), int(round(p0[1])))
            pt1 = (int(round(p1[0])) + width, int(round(p1[1])))
            cv2.circle(output, pt0, 2, color, -1)
            cv2.circle(output, pt1, 2, color, -1)
            if inlier:
                cv2.line(output, pt0, pt1, color, 1, cv2.LINE_AA)

        msg = self.bridge.cv2_to_imgmsg(output, encoding='bgr8')
        msg.header = header
        pub.publish(msg)

    def publish_point_cloud(self, name, state, points_3d, stamp):
        points = self.filter_cloud_points(points_3d)
        if self.convert_optical_to_ros and points.size > 0:
            points = (self.ros_from_optical @ points.T).T.astype(np.float32)

        cloud = self.make_point_cloud_msg(points, stamp, state.child_frame_id)
        self.point_cloud_pubs[name].publish(cloud)

        if name == 'deep':
            self.legacy_point_cloud_pub.publish(cloud)

    def publish_accumulated_map(self, name, state, points_3d, stamp):
        points = self.filter_cloud_points(points_3d)
        if points.size > 0:
            rotation, translation = self.output_pose_parts(state)
            if self.convert_optical_to_ros:
                points = (self.ros_from_optical @ points.T).T.astype(np.float32)
            world_points = (rotation @ points.T).T + translation
            state.map_points = np.vstack((state.map_points, world_points.astype(np.float32)))
            if state.map_points.shape[0] > self.max_map_points:
                state.map_points = state.map_points[-self.max_map_points:]

        cloud = self.make_point_cloud_msg(state.map_points, stamp, self.world_frame_id)
        self.map_point_cloud_pubs[name].publish(cloud)

    def filter_cloud_points(self, points_3d):
        points = np.asarray(points_3d, dtype=np.float32).reshape((-1, 3))
        if points.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        points = points[np.isfinite(points).all(axis=1)]
        if self.max_cloud_depth_m > 0.0 and points.size > 0:
            points = points[np.linalg.norm(points, axis=1) <= self.max_cloud_depth_m]
        return points.astype(np.float32)

    def output_pose_parts(self, state):
        rotation = state.pose[:3, :3]
        translation = state.pose[:3, 3]
        if self.convert_optical_to_ros:
            rotation = self.ros_from_optical @ rotation @ self.ros_from_optical.T
            translation = self.ros_from_optical @ translation
        return rotation, translation

    def make_point_cloud_msg(self, points, stamp, frame_id):
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        points = np.ascontiguousarray(points, dtype=np.float32)
        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.height = 1
        msg.width = points.shape[0]
        msg.fields = fields
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = msg.point_step * points.shape[0]
        msg.is_dense = True
        msg.data = points.tobytes()
        return msg

    def publish_status(self, metrics_by_backend):
        payload = {
            'title': 'Deep Learning Based Stereo Visual Odometry Performance Analysis',
            'visual_only': True,
            'deep_matcher': self.deep_matcher_name,
            'backends': metrics_by_backend,
        }
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self.status_pub.publish(msg)

        parts = []
        for name, metrics in metrics_by_backend.items():
            parts.append(
                f"{metrics['backend_label']}: "
                f"FPS={metrics['fps']:.1f}, "
                f"stereo={metrics['stereo_inlier_ratio']:.2f}, "
                f"PnP={metrics['pnp_inlier_ratio']:.2f}, "
                f"jitter={metrics['trajectory_jitter_m']:.4f}m"
            )
        self.get_logger().info(' | '.join(parts), throttle_duration_sec=1.0)

    def publish_dashboard_image(self, metrics_by_backend, header):
        image = np.full((520, 940, 3), 245, dtype=np.uint8)
        cv2.putText(
            image,
            'Stereo VO Comparison: Deep Features vs ORB-SLAM3',
            (24, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f'Visual-only | Deep matcher: {self.deep_matcher_name}',
            (24, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )

        y = 112
        for name, metrics in metrics_by_backend.items():
            state = self.backends[name]
            color = state.color
            cv2.putText(
                image,
                metrics['backend_label'],
                (28, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                color,
                2,
                cv2.LINE_AA,
            )
            y += 28
            self.draw_metric_row(image, y, 'FPS', metrics['fps'], 60.0, color, suffix='')
            y += 28
            self.draw_metric_row(image, y, 'Stereo inlier', metrics['stereo_inlier_ratio'], 1.0, color, suffix='')
            y += 28
            self.draw_metric_row(image, y, 'PnP inlier', metrics['pnp_inlier_ratio'], 1.0, color, suffix='')
            y += 28
            jitter_value = float(metrics['trajectory_jitter_m'])
            jitter_score = max(0.0, 1.0 - min(1.0, jitter_value / 0.05))
            self.draw_metric_row(image, y, 'Trajectory stability', jitter_score, 1.0, color, suffix='')
            y += 34
            detail = (
                f"kp L/R {metrics['keypoints_left']}/{metrics['keypoints_right']}  "
                f"stereo {metrics['stereo_ransac_inliers']}/{metrics['stereo_matches']}  "
                f"temporal {metrics['pnp_inliers']}/{metrics['pnp_correspondences']}  "
                f"lost {metrics['consecutive_failures']}"
            )
            cv2.putText(
                image,
                detail,
                (48, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (60, 60, 60),
                1,
                cv2.LINE_AA,
            )
            y += 46

        msg = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
        msg.header = header
        self.dashboard_pub.publish(msg)

    def draw_metric_row(self, image, y, label, value, max_value, color, suffix=''):
        x0 = 48
        bar_x = 230
        bar_w = 360
        bar_h = 15
        ratio = max(0.0, min(1.0, float(value) / max(max_value, 1.0e-9)))
        cv2.putText(
            image,
            label,
            (x0, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (45, 45, 45),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(image, (bar_x, y - 8), (bar_x + bar_w, y + bar_h - 8), (210, 210, 210), -1)
        cv2.rectangle(image, (bar_x, y - 8), (bar_x + int(bar_w * ratio), y + bar_h - 8), color, -1)
        cv2.rectangle(image, (bar_x, y - 8), (bar_x + bar_w, y + bar_h - 8), (160, 160, 160), 1)
        value_text = f'{value:.2f}{suffix}' if max_value <= 1.0 else f'{value:.1f}{suffix}'
        cv2.putText(
            image,
            value_text,
            (bar_x + bar_w + 18, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (45, 45, 45),
            1,
            cv2.LINE_AA,
        )


def main(args=None):
    rclpy.init(args=args)
    node = StereoVoComparison()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt, shutting down stereo VO comparison.')
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
