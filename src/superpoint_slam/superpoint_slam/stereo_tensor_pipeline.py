import rclpy
from rclpy.node import Node
import message_filters
from sensor_msgs.msg import ChannelFloat32, Image, Imu, PointCloud
from std_msgs.msg import Header, String
from geometry_msgs.msg import Point, Point32, PoseStamped, TransformStamped
from cv_bridge import CvBridge
import csv
from contextlib import nullcontext
from collections import deque
import os
import time
import torch
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import PointCloud2, PointField
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as R_scipy
from tf2_ros import TransformBroadcaster
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

import gtsam
from gtsam.symbol_shorthand import X, V, B

from superpoint_slam.models.superpoint import SuperPoint
from superpoint_slam.models.superglue import SuperGlue

try:
    from lightglue import LightGlue

    LIGHTGLUE_AVAILABLE = True
except Exception:
    LightGlue = None
    LIGHTGLUE_AVAILABLE = False

class StereoTensorPipeline(Node):
    def __init__(self):
        super().__init__('stereo_tensor_pipeline')
        self.bridge = CvBridge()

        # VINS-Fusion style aliases.  The original project keeps sensor topics,
        # temporal offset, IMU noise, and extrinsics in one config file; we accept
        # those names under the "vins." namespace while keeping the existing ROS 2
        # parameter names for compatibility.
        self.vins_imu_enabled = bool(self.declare_parameter('vins.imu', True).value)
        self.vins_num_of_cam = int(self.declare_parameter('vins.num_of_cam', 2).value)
        self.vins_image0_topic = self.declare_parameter('vins.image0_topic', '').value
        self.vins_image1_topic = self.declare_parameter('vins.image1_topic', '').value
        self.vins_imu_topic = self.declare_parameter('vins.imu_topic', '').value
        self.vins_image_width = int(self.declare_parameter('vins.image_width', 0).value)
        self.vins_image_height = int(self.declare_parameter('vins.image_height', 0).value)
        self.vins_estimate_td = bool(self.declare_parameter('vins.estimate_td', False).value)
        self.vins_td = float(self.declare_parameter('vins.td', 1.0e100).value)
        self.vins_acc_n = float(self.declare_parameter('vins.acc_n', -1.0).value)
        self.vins_gyr_n = float(self.declare_parameter('vins.gyr_n', -1.0).value)
        self.vins_acc_w = float(self.declare_parameter('vins.acc_w', -1.0).value)
        self.vins_gyr_w = float(self.declare_parameter('vins.gyr_w', -1.0).value)
        self.g_norm = float(self.declare_parameter('vins.g_norm', 9.81).value)
        self.vins_max_cnt = int(self.declare_parameter('vins.max_cnt', 0).value)
        self.vins_body_t_cam0_enabled = bool(self.declare_parameter('vins.use_body_T_cam0', False).value)
        self.body_T_cam0 = np.array(self.declare_parameter(
            'vins.body_T_cam0',
            [1.0, 0.0, 0.0, 0.0,
             0.0, 1.0, 0.0, 0.0,
             0.0, 0.0, 1.0, 0.0,
             0.0, 0.0, 0.0, 1.0]
        ).get_parameter_value().double_array_value, dtype=np.float64).reshape((4, 4))
        self.body_T_cam1 = np.array(self.declare_parameter(
            'vins.body_T_cam1',
            [1.0, 0.0, 0.0, 0.0,
             0.0, 1.0, 0.0, 0.0,
             0.0, 0.0, 1.0, 0.0,
             0.0, 0.0, 0.0, 1.0]
        ).get_parameter_value().double_array_value, dtype=np.float64).reshape((4, 4))
        
        # --- [성능 튜닝] SuperPoint/SuperGlue 모델 파라미터 선언 ---
        # YAML 파일에서 값을 읽어오며, 없으면 기본값을 사용합니다.
        configured_max_keypoints = self.declare_parameter('superpoint.max_keypoints', 384).value
        self.sp_max_keypoints = (
            int(configured_max_keypoints)
            if int(configured_max_keypoints) > 0
            else self.vins_max_cnt
        )
        self.sp_keypoint_threshold = self.declare_parameter('superpoint.keypoint_threshold', 0.005).value
        self.sg_match_threshold = self.declare_parameter('superglue.match_threshold', 0.15).value
        self.sg_sinkhorn_iterations = self.declare_parameter('superglue.sinkhorn_iterations', 10).value
        self.deep_matcher_requested = str(self.declare_parameter('deep.matcher', 'auto').value).lower()
        self.publish_vins_external_features = bool(
            self.declare_parameter('vins_external_features.enable', False).value
        )
        self.vins_external_feature_topic = self.declare_parameter(
            'vins_external_features.topic', '/feature_tracker/feature'
        ).value
        self.vins_external_feature_max_count = max(
            0,
            int(self.declare_parameter('vins_external_features.max_count', 0).value),
        )
        self.vins_external_feature_ransac_px = max(
            0.0,
            float(self.declare_parameter(
                'vins_external_features.temporal_ransac_threshold_px', 1.5
            ).value),
        )
        self.vins_external_feature_stereo_priority = bool(
            self.declare_parameter(
                'vins_external_features.stereo_priority', False
            ).value
        )
        self.vins_external_feature_require_stereo = bool(
            self.declare_parameter(
                'vins_external_features.require_stereo', False
            ).value
        )
        self.vins_external_feature_min_stereo_count = max(
            0,
            int(self.declare_parameter(
                'vins_external_features.min_stereo_count', 0
            ).value),
        )
        self.vins_external_feature_max_new_ratio = min(
            1.0,
            max(
                0.0,
                float(self.declare_parameter(
                    'vins_external_features.max_new_ratio', 1.0
                ).value),
            ),
        )
        self.vins_external_feature_min_tracked_ratio = min(
            1.0,
            max(
                0.0,
                float(self.declare_parameter(
                    'vins_external_features.min_tracked_ratio', 0.0
                ).value),
            ),
        )
        self.vins_external_feature_max_track_displacement_px = max(
            0.0,
            float(self.declare_parameter(
                'vins_external_features.max_track_displacement_px', 0.0
            ).value),
        )
        self.vins_external_feature_max_velocity = max(
            0.0,
            float(self.declare_parameter(
                'vins_external_features.max_normalized_velocity', 0.0
            ).value),
        )
        self.vins_external_feature_grid_rows = max(
            1,
            int(self.declare_parameter('vins_external_features.grid_rows', 1).value),
        )
        self.vins_external_feature_grid_cols = max(
            1,
            int(self.declare_parameter('vins_external_features.grid_cols', 1).value),
        )
        self.vins_external_feature_frontend_only = bool(
            self.declare_parameter(
                'vins_external_features.frontend_only', False
            ).value
        )
        self.input_qos_depth = max(1, int(self.declare_parameter('processing.input_qos_depth', 1).value))
        self.image_reliability = str(
            self.declare_parameter('processing.image_reliability', 'best_effort').value
        ).strip().lower()
        self.sync_queue_size = max(1, int(self.declare_parameter('processing.sync_queue_size', 2).value))
        self.sync_slop = float(self.declare_parameter('processing.sync_slop', 0.02).value)
        self.frame_stride = max(1, int(self.declare_parameter('processing.frame_stride', 1).value))
        self.max_frame_age_sec = float(self.declare_parameter('processing.max_frame_age_sec', 0.0).value)
        configured_left_topic = self.declare_parameter('topics.left_image', '/left/image_raw').value
        configured_right_topic = self.declare_parameter('topics.right_image', '/right/image_raw').value
        configured_imu_topic = self.declare_parameter('topics.imu', '/imu/data_raw').value
        self.left_image_topic = self.vins_image0_topic or configured_left_topic
        self.right_image_topic = self.vins_image1_topic or configured_right_topic
        self.imu_topic = self.vins_imu_topic or configured_imu_topic
        configured_processing_width = int(self.declare_parameter('processing.image_width', 640).value)
        configured_processing_height = int(self.declare_parameter('processing.image_height', 480).value)
        self.processing_width = self.vins_image_width if self.vins_image_width > 0 else configured_processing_width
        self.processing_height = self.vins_image_height if self.vins_image_height > 0 else configured_processing_height
        self.clahe_enabled = bool(
            self.declare_parameter('preprocessing.clahe_enable', False).value
        )
        self.clahe_clip_limit = max(
            0.1,
            float(self.declare_parameter('preprocessing.clahe_clip_limit', 2.0).value),
        )
        self.clahe_grid_size = max(
            1,
            int(self.declare_parameter('preprocessing.clahe_grid_size', 8).value),
        )
        self.clahe = (
            cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=(self.clahe_grid_size, self.clahe_grid_size),
            )
            if self.clahe_enabled else None
        )
        self.publish_match_visualization = bool(
            self.declare_parameter('visualization.publish_match_image', True).value
        )
        self.min_inliers_for_update = max(8, int(self.declare_parameter('vio.min_inliers_for_update', 12).value))
        self.pnp_reprojection_error_px = max(
            0.5,
            float(self.declare_parameter('vo.pnp_reprojection_error_px', 3.0).value),
        )
        self.pnp_iterations = max(
            50,
            int(self.declare_parameter('vo.pnp_iterations', 100).value),
        )
        self.pnp_confidence = min(
            0.999,
            max(0.5, float(self.declare_parameter('vo.pnp_confidence', 0.99).value)),
        )
        self.vo_translation_scale = max(
            1.0e-6,
            float(self.declare_parameter('vo.translation_scale', 1.0).value),
        )
        self.rotation_check_enabled = bool(
            self.declare_parameter('vo.rotation_check.enable', True).value
        )
        self.rotation_check_replace_with_essential = bool(
            self.declare_parameter('vo.rotation_check.replace_with_essential', False).value
        )
        self.rotation_check_reject_inconsistent = bool(
            self.declare_parameter('vo.rotation_check.reject_inconsistent', True).value
        )
        self.rotation_check_min_inliers = max(
            8,
            int(self.declare_parameter('vo.rotation_check.min_inliers', 80).value),
        )
        self.rotation_check_min_inlier_ratio = max(
            0.0,
            float(self.declare_parameter('vo.rotation_check.min_inlier_ratio', 0.25).value),
        )
        self.rotation_check_max_epipolar_error_px = max(
            0.1,
            float(self.declare_parameter('vo.rotation_check.max_epipolar_error_px', 1.0).value),
        )
        self.rotation_check_disagreement_deg = max(
            0.0,
            float(self.declare_parameter('vo.rotation_check.disagreement_deg', 1.5).value),
        )
        self.rotation_check_reject_disagreement_deg = max(
            self.rotation_check_disagreement_deg,
            float(self.declare_parameter('vo.rotation_check.reject_disagreement_deg', 6.0).value),
        )
        self.motion_ba_enabled = bool(self.declare_parameter('motion_ba.enable', True).value)
        self.motion_ba_min_inliers = max(6, int(self.declare_parameter('motion_ba.min_inliers', 12).value))
        self.motion_ba_max_iterations = max(1, int(self.declare_parameter('motion_ba.max_iterations', 20).value))
        self.motion_ba_epsilon = max(1.0e-12, float(self.declare_parameter('motion_ba.epsilon', 1.0e-6).value))
        self.sliding_window_ba_enabled = bool(
            self.declare_parameter('sliding_window_ba.enable', True).value
        )
        self.sliding_window_ba_size = max(
            1,
            int(self.declare_parameter('sliding_window_ba.window_size', 5).value),
        )
        self.sliding_window_ba_min_observations = max(
            8,
            int(self.declare_parameter('sliding_window_ba.min_observations', 80).value),
        )
        self.sliding_window_ba_max_observations_per_frame = max(
            8,
            int(self.declare_parameter('sliding_window_ba.max_observations_per_frame', 160).value),
        )
        self.sliding_window_ba_observation_gate_px = max(
            0.0,
            float(self.declare_parameter('sliding_window_ba.observation_gate_px', 5.0).value),
        )
        self.sliding_window_ba_joint_enabled = bool(
            self.declare_parameter('sliding_window_ba.joint_optimize_landmarks', False).value
        )
        self.sliding_window_ba_joint_max_landmarks = max(
            8,
            int(self.declare_parameter('sliding_window_ba.joint_max_landmarks', 80).value),
        )
        self.sliding_window_ba_joint_min_track_observations = max(
            2,
            int(self.declare_parameter('sliding_window_ba.joint_min_track_observations', 3).value),
        )
        self.sliding_window_ba_joint_interval = max(
            1,
            int(self.declare_parameter('sliding_window_ba.joint_interval_frames', 5).value),
        )
        self.sliding_window_ba_landmark_prior_sigma = max(
            1.0e-6,
            float(self.declare_parameter('sliding_window_ba.landmark_prior_sigma_m', 0.30).value),
        )
        self.sliding_window_ba_max_iterations = max(
            1,
            int(self.declare_parameter('sliding_window_ba.max_iterations', 15).value),
        )
        self.sliding_window_ba_huber_loss_px = max(
            0.1,
            float(self.declare_parameter('sliding_window_ba.huber_loss_px', 3.0).value),
        )
        self.sliding_window_ba_max_reprojection_error_px = max(
            0.0,
            float(self.declare_parameter('sliding_window_ba.max_reprojection_error_px', 2.2).value),
        )
        self.sliding_window_ba_min_error_improvement_px = max(
            0.0,
            float(self.declare_parameter('sliding_window_ba.min_error_improvement_px', 0.05).value),
        )
        self.sliding_window_ba_min_error_improvement_ratio = max(
            0.0,
            float(self.declare_parameter('sliding_window_ba.min_error_improvement_ratio', 0.03).value),
        )
        self.sliding_window_ba_pose_prior_translation_sigma = max(
            1.0e-6,
            float(self.declare_parameter('sliding_window_ba.pose_prior_translation_sigma_m', 1.0).value),
        )
        self.sliding_window_ba_pose_prior_rotation_sigma_deg = max(
            1.0e-6,
            float(self.declare_parameter('sliding_window_ba.pose_prior_rotation_sigma_deg', 10.0).value),
        )
        self.sliding_window_ba_max_correction_m = max(
            0.0,
            float(self.declare_parameter('sliding_window_ba.max_correction_m', 1.0).value),
        )
        self.sliding_window_ba_max_correction_deg = max(
            0.0,
            float(self.declare_parameter('sliding_window_ba.max_correction_deg', 8.0).value),
        )
        self.keyframe_tracking_enabled = bool(
            self.declare_parameter('tracking.use_keyframe_references', False).value
        )
        self.keyframe_tracking_fallback_only = bool(
            self.declare_parameter('tracking.keyframe_fallback_only', True).value
        )
        self.keyframe_tracking_previous_min_inliers = max(
            8,
            int(self.declare_parameter('tracking.previous_min_inliers', 120).value),
        )
        self.keyframe_tracking_previous_max_reprojection_error = max(
            0.0,
            float(self.declare_parameter('tracking.previous_max_reprojection_error_px', 1.2).value),
        )
        self.keyframe_tracking_recent_count = max(
            0,
            int(self.declare_parameter('tracking.recent_keyframes', 5).value),
        )
        self.keyframe_tracking_min_inliers = max(
            8,
            int(self.declare_parameter('tracking.min_keyframe_reference_inliers', 80).value),
        )
        self.keyframe_tracking_consistency_enabled = bool(
            self.declare_parameter('tracking.keyframe_consistency_check', True).value
        )
        self.keyframe_tracking_max_translation_diff = max(
            0.0,
            float(self.declare_parameter('tracking.keyframe_max_translation_diff_m', 0.75).value),
        )
        self.keyframe_tracking_max_rotation_diff_deg = max(
            0.0,
            float(self.declare_parameter('tracking.keyframe_max_rotation_diff_deg', 8.0).value),
        )
        self.keyframe_tracking_min_inlier_ratio = max(
            1.0,
            float(self.declare_parameter('tracking.keyframe_min_inlier_ratio', 1.15).value),
        )
        self.metrics_enabled = bool(self.declare_parameter('metrics.enable_csv', True).value)
        self.metrics_csv_path = self.declare_parameter('metrics.csv_path', '').value
        self.metrics_flush_every = max(1, int(self.declare_parameter('metrics.flush_every', 10).value))
        self.metrics_file = None
        self.metrics_writer = None
        self.metrics_rows_since_flush = 0
        self.metrics_fields = [
            'wall_time_ns',
            'frame_stamp_ns',
            'corrected_stamp_ns',
            'frame_index',
            'processed',
            'dropped_reason',
            'frame_age_sec',
            'processing_time_ms',
            'keypoints_left',
            'keypoints_right',
            'deep_matcher',
            'stereo_matches',
            'stereo_epipolar_error_px',
            'valid_depth_points',
            'depth_median_m',
            'vins_external_features_published',
            'vins_external_stereo_features',
            'vins_external_rejected_reason',
            'temporal_matches',
            'pnp_inliers',
            'pnp_reprojection_error_px',
            'essential_inliers',
            'essential_inlier_ratio',
            'essential_rotation_deg',
            'pnp_rotation_deg',
            'rotation_disagreement_deg',
            'rotation_source',
            'tracking_reference',
            'tracking_rejected_references',
            'vo_translation_scale',
            'motion_translation_m',
            'motion_ba_enabled',
            'motion_ba_applied',
            'motion_ba_reprojection_error_px',
            'sliding_window_ba_enabled',
            'sliding_window_ba_applied',
            'sliding_window_ba_mode',
            'sliding_window_ba_poses',
            'sliding_window_ba_landmarks',
            'sliding_window_ba_observations',
            'sliding_window_ba_initial_error_px',
            'sliding_window_ba_reprojection_error_px',
            'sliding_window_ba_correction_m',
            'sliding_window_ba_correction_deg',
            'imu_samples',
            'tracking_lost',
            'vio_updated',
            'consecutive_failures',
            'keyframe_added',
            'map_points_added',
            'filtered_map_points',
            'map_points',
            'loop_candidate_status',
            'loop_candidate_count',
            'loop_best_score',
            'loop_best_keyframe_id',
            'loop_candidates_over_threshold',
            'loop_closure_detected',
            'loop_closure_score',
            'loop_closure_keyframe_id',
            'loop_closure_inliers',
            'loop_closure_reprojection_error_px',
            'pose_graph_optimized',
            'pose_graph_status',
            'pose_graph_latest_correction_m',
            'pose_graph_latest_correction_deg',
            'pose_graph_max_keyframe_correction_m',
            'pose_x_m',
            'pose_y_m',
            'pose_z_m',
            'pose_qx',
            'pose_qy',
            'pose_qz',
            'pose_qw',
            'calibration_status',
            'calibration_warnings',
        ]
        self._init_metrics_logger()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f'Using device: {self.device}')
        self.get_logger().info(f'SuperPoint max keypoints: {self.sp_max_keypoints}')
        if self.device.type == 'cuda':
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, 'set_float32_matmul_precision'):
                torch.set_float32_matmul_precision('high')

        # --- [수정] 파라미터를 사용하여 모델 초기화 ---
        superpoint_config = {
            'nms_radius': 4,
            'keypoint_threshold': self.sp_keypoint_threshold,
            'max_keypoints': self.sp_max_keypoints
        }
        superglue_config = {
            'weights': 'indoor',
            'sinkhorn_iterations': self.sg_sinkhorn_iterations,
            'match_threshold': self.sg_match_threshold
        }
        self.superpoint = SuperPoint(superpoint_config).to(self.device).eval()
        self.superglue_config = superglue_config
        self.superglue = None
        self.lightglue = None
        self.deep_matcher_name = ''
        if self.deep_matcher_requested in ('auto', 'lightglue') and LIGHTGLUE_AVAILABLE:
            try:
                self.lightglue = LightGlue(features='superpoint').to(self.device).eval()
                self.deep_matcher_name = 'lightglue'
            except Exception as exc:
                self.get_logger().warn(f'LightGlue init failed, falling back to SuperGlue: {exc}')

        if self.lightglue is None:
            if self.deep_matcher_requested == 'lightglue':
                self.get_logger().warn('LightGlue is not installed; using SuperGlue as the deep matcher.')
            self.ensure_superglue()
            self.deep_matcher_name = 'superglue'

        self.get_logger().info(f'Deep matcher: {self.deep_matcher_name}')

        # 소프트웨어 시간 동기화를 위한 Time Offset 파라미터 (단위: 초)
        # (Kalibr 등으로 구한 카메라와 IMU의 시간차. 예: 카메라가 0.02초 늦게 들어온다면 0.02 입력)
        configured_time_offset = self.declare_parameter('cam_imu_time_offset', 0.0).value
        self.cam_imu_time_offset = self.vins_td if abs(self.vins_td) < 1.0e50 else configured_time_offset

        # 카메라 내부 파라미터 및 스테레오 베이스라인 파라미터 (캘리브레이션 값으로 수정 필요)
        self.fx = self.declare_parameter('fx', 320.0).value
        self.fy = self.declare_parameter('fy', 320.0).value
        self.cx = self.declare_parameter('cx', 320.0).value
        self.cy = self.declare_parameter('cy', 240.0).value
        self.baseline = self.declare_parameter('baseline', 0.12).value  # 예: 12cm (0.12m)

        # [안정성] 3D 좌표 계산 시 사용할 최소 시차(disparity) 값. 너무 먼 포인트(신뢰도 낮음)를 필터링합니다.
        self.min_disparity = float(self.declare_parameter('triangulation.min_disparity', 1.0).value)
        self.max_epipolar_error = float(self.declare_parameter('triangulation.max_epipolar_error', 2.0).value)
        self.triangulation_min_depth_m = max(
            0.0,
            float(self.declare_parameter('triangulation.min_depth_m', 0.2).value),
        )
        self.triangulation_max_depth_m = float(
            self.declare_parameter('triangulation.max_depth_m', 80.0).value
        )

        # IMU 좌표계 -> 카메라 좌표계(ROS 표준: X-right, Y-down, Z-forward) 변환 매트릭스
        # oCamS-1MGN-U의 IMU 축과 카메라 축의 관계에 따라 이 매트릭스를 조정해야 합니다.
        # 아래는 oCamS-1MGN-U의 일반적인 축(IMU: x-fwd, y-left, z-up)을 가정한 기본값입니다.
        # CAM_x = -IMU_y, CAM_y = -IMU_z, CAM_z = IMU_x
        configured_imu_cam_rot = np.array(self.declare_parameter(
            'imu_cam_rotation',
            [ 0.0, -1.0,  0.0,
              0.0,  0.0, -1.0,
              1.0,  0.0,  0.0 ]
        ).get_parameter_value().double_array_value).reshape((3, 3))
        if self.vins_body_t_cam0_enabled:
            # VINS-Fusion stores body_T_cam (IMU/body <- camera).  IMU vectors are
            # rotated into the camera frame with the inverse rotation.
            self.imu_cam_rot_matrix = self.body_T_cam0[:3, :3].T
        else:
            self.imu_cam_rot_matrix = configured_imu_cam_rot
        if self.vins_imu_enabled:
            self.get_logger().info(f"Using IMU-to-Camera rotation matrix:\n{self.imu_cam_rot_matrix}")
        if self.vins_estimate_td:
            self.get_logger().warn(
                'vins.estimate_td is enabled, but this ROS 2 pipeline only uses the initial td value.',
                throttle_duration_sec=5.0
            )

        # VIO 초기화 안정성을 위해, 지정된 프레임 수 동안은 IMU 바이어스 추정을 비활성화합니다.
        # 이 시간 동안 시스템은 충분한 움직임(Motion Excitation)을 확보해야 합니다.
        self.initial_frames_no_bias_estimation = self.declare_parameter('initial_frames_no_bias_estimation', 10).value

        self.imu_buffer = [] 
        self.last_image_time = None 
        self.prev_left_data = None
        self.vins_previous_feature_ids = None
        self.vins_previous_feature_ages = None
        self.vins_previous_right_keypoints = None
        self.vins_next_feature_id = 0
        self.process_counter = 0
        self.received_stereo_frames = 0
        self.consecutive_failures = 0
        self.max_consecutive_failures = self.declare_parameter('max_consecutive_failures', 10).value
        configured_acc_n = float(self.declare_parameter('imu.acc_noise_density', np.sqrt(1e-3)).value)
        configured_gyr_n = float(self.declare_parameter('imu.gyro_noise_density', np.sqrt(1e-4)).value)
        configured_acc_w = float(self.declare_parameter('imu.acc_random_walk', 1e-4).value)
        configured_gyr_w = float(self.declare_parameter('imu.gyro_random_walk', 1e-4).value)
        self.acc_noise_density = max(1e-12, self.vins_acc_n if self.vins_acc_n > 0.0 else configured_acc_n)
        self.gyro_noise_density = max(1e-12, self.vins_gyr_n if self.vins_gyr_n > 0.0 else configured_gyr_n)
        self.acc_random_walk = max(1e-12, self.vins_acc_w if self.vins_acc_w > 0.0 else configured_acc_w)
        self.gyro_random_walk = max(1e-12, self.vins_gyr_w if self.vins_gyr_w > 0.0 else configured_gyr_w)
        self.imu_integration_sigma = max(1e-12, float(self.declare_parameter('imu.integration_sigma', 1e-4).value))

        # GTSAM iSAM2 최적화기 및 팩터 그래프 초기화
        self.isam2_params = gtsam.ISAM2Params()
        self.isam2_params.setRelinearizeThreshold(0.1)
        self.isam2_params.setFactorization("CHOLESKY") # 더 안정적인 Cholesky 분해 사용
        self.isam2 = gtsam.ISAM2(self.isam2_params)

        self.graph = gtsam.NonlinearFactorGraph()
        self.initial_values = gtsam.Values()
        
        # 현재 상태 추적용 변수
        self.current_pose = gtsam.Pose3()
        self.output_pose_residual = gtsam.Pose3()
        self.output_pose_smoothing_remaining = 0
        self.current_velocity = np.zeros(3)
        self.current_bias = gtsam.imuBias.ConstantBias()
        self.frame_index = 0
        self.tracking_frames = deque(maxlen=self.sliding_window_ba_size)

        imu_params = gtsam.PreintegrationParams.MakeSharedU(self.g_norm)
        imu_params.setAccelerometerCovariance(np.eye(3) * self.acc_noise_density ** 2)
        imu_params.setGyroscopeCovariance(np.eye(3) * self.gyro_noise_density ** 2)
        imu_params.setIntegrationCovariance(np.eye(3) * self.imu_integration_sigma ** 2)
        if hasattr(imu_params, 'setBiasAccCovariance'):
            imu_params.setBiasAccCovariance(np.eye(3) * self.acc_random_walk ** 2)
        if hasattr(imu_params, 'setBiasOmegaCovariance'):
            imu_params.setBiasOmegaCovariance(np.eye(3) * self.gyro_random_walk ** 2)
        if self.vins_imu_enabled:
            self.get_logger().info(
                'Using IMU noise: '
                f'acc_noise_density={self.acc_noise_density}, '
                f'gyro_noise_density={self.gyro_noise_density}, '
                f'acc_random_walk={self.acc_random_walk}, '
                f'gyro_random_walk={self.gyro_random_walk}'
            )

        self.imu_preintegrator = gtsam.PreintegratedImuMeasurements(imu_params, self.current_bias)

        self.imu_cb_group = ReentrantCallbackGroup()
        if self.vins_imu_enabled:
            self.imu_sub = self.create_subscription(
                Imu, self.imu_topic, self.imu_callback, 10, callback_group=self.imu_cb_group
            )
        else:
            self.imu_sub = None
            self.get_logger().info('IMU disabled: running stereo vision-only mode')

        image_reliability_policy = (
            ReliabilityPolicy.RELIABLE
            if self.image_reliability == 'reliable'
            else ReliabilityPolicy.BEST_EFFORT
        )
        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=self.input_qos_depth,
            reliability=image_reliability_policy,
        )
        self.left_sub = message_filters.Subscriber(self, Image, self.left_image_topic, qos_profile=image_qos)
        self.right_sub = message_filters.Subscriber(self, Image, self.right_image_topic, qos_profile=image_qos)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.left_sub, self.right_sub],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop
        )
        self.ts.registerCallback(self.stereo_callback)
        self.get_logger().info(
            f'Subscribed stereo images: left={self.left_image_topic}, right={self.right_image_topic}'
        )
        if self.vins_imu_enabled:
            self.get_logger().info(f'Subscribed IMU: {self.imu_topic}')

        self.match_pub = self.create_publisher(Image, '/vo_compare/deep/stereo_matches', 1)
        self.vins_feature_pub = (
            self.create_publisher(PointCloud, self.vins_external_feature_topic, 10)
            if self.publish_vins_external_features else None
        )
        if self.vins_feature_pub is not None:
            self.get_logger().info(
                f'Publishing SuperPoint/LightGlue tracks for VINS: '
                f'{self.vins_external_feature_topic}'
            )
        self.dashboard_pub = self.create_publisher(Image, '/vo_compare/dashboard', 1)
        self.dashboard_history = {
            'processing_time_ms': deque(maxlen=120),
            'stereo_matches': deque(maxlen=120),
            'pnp_inliers': deque(maxlen=120),
        }
        self.odom_pub = self.create_publisher(Odometry, '/camera/odometry', 1)
        self.point_cloud_pub = self.create_publisher(PointCloud2, '/vo_compare/deep/point_cloud', 1)
        self.world_point_cloud_pub = self.create_publisher(PointCloud2, '/vo_compare/deep/map_points', 1)
        self.trajectory_pub = self.create_publisher(Path, '/camera/trajectory', 1)
        self.loop_marker_pub = self.create_publisher(Marker, '/camera/loop_closures', 1)
        self.calibration_diag_pub = self.create_publisher(String, '/camera/calibration_diagnostics', 1)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.publish_base_link_odometry = bool(self.declare_parameter('output.publish_base_link_odometry', True).value)
        self.publish_current_cloud = bool(self.declare_parameter('output.publish_current_cloud', True).value)
        self.world_frame_id = self.declare_parameter('output.world_frame_id', 'world').value
        self.base_frame_id = self.declare_parameter('output.base_frame_id', 'base_link').value
        self.camera_frame_id = self.declare_parameter('output.camera_frame_id', 'camera_frame').value
        # ROS optical camera frame: x right, y down, z forward.
        # ROS base_link frame: x forward, y left, z up.
        self.body_from_optical = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ])

        # [추가] 맵핑(Mapping) 관련 파라미터
        self.enable_mapping = self.declare_parameter('mapping.enable', False).value
        self.map_voxel_size = self.declare_parameter('mapping.voxel_size', 0.05).value # 5cm
        self.map_min_depth = float(self.declare_parameter('mapping.min_depth_m', 0.2).value)
        self.map_max_depth = float(self.declare_parameter('mapping.max_depth_m', 5.0).value)
        self.map_max_abs_x = float(self.declare_parameter('mapping.max_abs_x_m', 0.0).value)
        self.map_max_abs_y = float(self.declare_parameter('mapping.max_abs_y_m', 0.0).value)
        self.current_cloud_use_filtered_points = bool(
            self.declare_parameter('mapping.current_cloud_use_filtered_points', True).value
        )
        self.clear_current_cloud_on_tracking_lost = bool(
            self.declare_parameter('mapping.clear_current_cloud_on_tracking_lost', True).value
        )
        self.keyframe_min_translation = float(self.declare_parameter('mapping.keyframe_min_translation_m', 0.05).value)
        self.keyframe_min_rotation_deg = float(self.declare_parameter('mapping.keyframe_min_rotation_deg', 3.0).value)
        self.keyframe_min_inliers = int(self.declare_parameter('mapping.keyframe_min_inliers', 80).value)
        self.keyframe_max_reprojection_error = float(
            self.declare_parameter('mapping.keyframe_max_reprojection_error_px', 2.5).value
        )
        self.keyframe_max_epipolar_error = float(
            self.declare_parameter('mapping.keyframe_max_epipolar_error_px', 0.0).value
        )
        self.keyframe_min_points = int(self.declare_parameter('mapping.keyframe_min_points', 30).value)
        self.map_clear_on_start = bool(self.declare_parameter('mapping.clear_on_start', True).value)
        self.map_clear_on_reset = bool(self.declare_parameter('mapping.clear_on_reset', False).value)
        self.visualization_clear_on_start = bool(
            self.declare_parameter('visualization.clear_on_start', True).value
        )
        self.visualization_startup_clear_repeats = max(
            1,
            int(self.declare_parameter('visualization.startup_clear_repeats', 5).value),
        )
        self.map_save_directory = self.declare_parameter(
            'mapping.save_directory',
            os.path.join(os.path.expanduser('~'), '.ros', 'maps')
        ).value
        self.map_save_on_shutdown = bool(self.declare_parameter('mapping.save_on_shutdown', False).value)
        self.trajectory_max_length = int(self.declare_parameter('mapping.trajectory_max_length', 5000).value)
        self.trajectory_save_directory = self.declare_parameter(
            'trajectory.save_directory',
            os.path.join(os.path.expanduser('~'), '.ros', 'trajectories')
        ).value
        self.trajectory_save_format = self.declare_parameter('trajectory.save_format', 'tum').value
        self.trajectory_save_on_shutdown = bool(self.declare_parameter('trajectory.save_on_shutdown', False).value)

        self.vo_max_translation_per_frame = float(
            self.declare_parameter('vo.max_translation_per_frame_m', 0.0).value
        )
        self.vo_translation_gate_nominal_dt = float(
            self.declare_parameter('vo.translation_gate_nominal_dt_sec', 0.1).value
        )
        self.vo_max_rotation_per_frame_deg = float(
            self.declare_parameter('vo.max_rotation_per_frame_deg', 0.0).value
        )
        self.vo_max_velocity_mps = float(
            self.declare_parameter('vo.max_velocity_mps', 0.0).value
        )
        self.vo_require_forward_motion = bool(
            self.declare_parameter('vo.require_forward_motion', False).value
        )
        self.vo_min_forward_fraction = float(
            self.declare_parameter('vo.min_forward_fraction', 0.0).value
        )
        self.vo_max_direction_change_deg = float(
            self.declare_parameter('vo.max_direction_change_deg', 0.0).value
        )
        self.vo_direction_gate_min_translation = float(
            self.declare_parameter('vo.direction_gate_min_translation_m', 0.2).value
        )
        self.vo_straight_filter_enabled = bool(
            self.declare_parameter('vo.straight_motion_filter_enable', False).value
        )
        self.vo_straight_filter_min_translation = float(
            self.declare_parameter('vo.straight_motion_min_translation_m', 0.2).value
        )
        self.vo_straight_filter_min_forward_fraction = float(
            self.declare_parameter('vo.straight_motion_min_forward_fraction', 0.85).value
        )
        self.vo_straight_filter_lateral_fraction = float(
            self.declare_parameter('vo.straight_motion_lateral_fraction_deadband', 0.08).value
        )
        self.vo_straight_filter_yaw_deadband_deg = float(
            self.declare_parameter('vo.straight_motion_yaw_deadband_deg', 0.7).value
        )
        self.vo_straight_filter_damping = min(
            1.0,
            max(0.0, float(self.declare_parameter('vo.straight_motion_damping', 0.0).value)),
        )

        self.loop_closure_enabled = bool(self.declare_parameter('loop_closure.enable', True).value)
        self.loop_similarity_threshold = float(self.declare_parameter('loop_closure.similarity_threshold', 0.88).value)
        self.loop_min_keyframe_gap = int(self.declare_parameter('loop_closure.min_keyframe_gap', 10).value)
        self.loop_max_candidates = int(self.declare_parameter('loop_closure.max_candidates', 200).value)
        self.loop_sliding_window_enabled = bool(
            self.declare_parameter('loop_closure.sliding_window_enable', True).value
        )
        configured_loop_window_size = int(
            self.declare_parameter('loop_closure.sliding_window_size', 0).value
        )
        if configured_loop_window_size > 0:
            self.loop_sliding_window_size = configured_loop_window_size
        elif self.loop_max_candidates > 0:
            self.loop_sliding_window_size = self.loop_max_candidates
        else:
            self.loop_sliding_window_size = 200
        self.loop_min_visual_inliers = int(self.declare_parameter('loop_closure.min_visual_inliers', 80).value)
        self.loop_min_geometric_inliers = int(
            self.declare_parameter('loop_closure.min_geometric_inliers', 30).value
        )
        self.loop_max_reprojection_error = float(
            self.declare_parameter('loop_closure.max_reprojection_error_px', 3.0).value
        )
        self.loop_top_k_candidates = max(
            1,
            int(self.declare_parameter('loop_closure.top_k_candidates', 5).value),
        )

        self.pose_graph_enabled = bool(self.declare_parameter('pose_graph.enable', True).value)
        self.pose_graph_optimize_on_loop = bool(
            self.declare_parameter('pose_graph.optimize_on_loop', True).value
        )
        self.pose_graph_prior_sigma = float(self.declare_parameter('pose_graph.prior_sigma', 1.0e-3).value)
        self.pose_graph_odom_translation_sigma = float(
            self.declare_parameter('pose_graph.odom_translation_sigma', 0.08).value
        )
        self.pose_graph_odom_rotation_sigma = float(
            self.declare_parameter('pose_graph.odom_rotation_sigma', 0.08).value
        )
        self.pose_graph_loop_translation_sigma = float(
            self.declare_parameter('pose_graph.loop_translation_sigma', 0.03).value
        )
        self.pose_graph_loop_rotation_sigma = float(
            self.declare_parameter('pose_graph.loop_rotation_sigma', 0.03).value
        )
        self.pose_graph_loop_adaptive_noise_enabled = bool(
            self.declare_parameter('pose_graph.loop_adaptive_noise_enable', False).value
        )
        self.pose_graph_loop_min_sigma = float(
            self.declare_parameter('pose_graph.loop_min_sigma', 0.015).value
        )
        self.pose_graph_loop_max_sigma = float(
            self.declare_parameter('pose_graph.loop_max_sigma', 0.08).value
        )
        self.pose_graph_loop_reference_inliers = max(
            1.0,
            float(self.declare_parameter('pose_graph.loop_reference_inliers', 200.0).value),
        )
        self.pose_graph_loop_reference_reprojection_px = max(
            1.0e-6,
            float(self.declare_parameter('pose_graph.loop_reference_reprojection_px', 1.0).value),
        )
        self.pose_graph_loop_huber_k = max(
            0.0,
            float(self.declare_parameter('pose_graph.loop_huber_k', 1.5).value),
        )
        self.pose_graph_max_latest_correction_m = float(
            self.declare_parameter('pose_graph.max_latest_correction_m', 3.0).value
        )
        self.pose_graph_max_latest_correction_deg = float(
            self.declare_parameter('pose_graph.max_latest_correction_deg', 20.0).value
        )
        self.pose_graph_max_keyframe_correction_m = float(
            self.declare_parameter('pose_graph.max_keyframe_correction_m', 8.0).value
        )
        self.pose_graph_output_smoothing_enabled = bool(
            self.declare_parameter('pose_graph.output_smoothing_enable', True).value
        )
        self.pose_graph_output_smoothing_frames = max(
            1,
            int(self.declare_parameter('pose_graph.output_smoothing_frames', 20).value),
        )
        self.pose_graph_output_smoothing_min_translation_m = max(
            0.0,
            float(self.declare_parameter(
                'pose_graph.output_smoothing_min_translation_m', 0.5
            ).value),
        )
        self.pose_graph_output_smoothing_min_rotation_deg = max(
            0.0,
            float(self.declare_parameter(
                'pose_graph.output_smoothing_min_rotation_deg', 5.0
            ).value),
        )

        self.calibration_diag_enabled = bool(self.declare_parameter('calibration_diagnostics.enable', True).value)
        self.calib_epipolar_warn_px = float(
            self.declare_parameter('calibration_diagnostics.epipolar_warn_px', 1.5).value
        )
        self.calib_min_valid_depth_points = int(
            self.declare_parameter('calibration_diagnostics.min_valid_depth_points', 50).value
        )
        self.calib_depth_min_m = float(
            self.declare_parameter('calibration_diagnostics.depth_median_min_m', 0.2).value
        )
        self.calib_depth_max_m = float(
            self.declare_parameter('calibration_diagnostics.depth_median_max_m', 8.0).value
        )
        self.calib_log_period_sec = float(
            self.declare_parameter('calibration_diagnostics.log_period_sec', 2.0).value
        )
        self.map_points_dict = {}
        self.last_keyframe_pose = None
        self.keyframe_count = 0
        self.keyframes = []
        self.pose_graph_edges = []
        self.loop_edges = []
        self.loop_candidate_window = []
        self.loop_window_next_index = 0
        self.loop_candidate_descriptor_matrix = None
        self.loop_marker_id = 0
        self.last_pose_graph_status = {}
        self.last_loop_candidate_status = {}
        self.last_calibration_diag_time = 0.0
        self.latest_calibration_status = 'UNKNOWN'
        self.latest_calibration_warnings = ''
        self.last_vo_translation = None
        self.tracking_frames = deque(maxlen=self.sliding_window_ba_size)
        self.get_logger().info(
            'Loop closure sliding window: '
            f'enabled={self.loop_sliding_window_enabled}, '
            f'size={self.loop_sliding_window_size}, '
            f'min_keyframe_gap={self.loop_min_keyframe_gap}'
        )
        self.trajectory_msg = Path()
        self.trajectory_msg.header.frame_id = self.world_frame_id
        self.startup_clear_count = 0
        self.save_map_srv = self.create_service(Trigger, '/save_map', self.save_map_callback)
        self.clear_map_srv = self.create_service(Trigger, '/clear_map', self.clear_map_callback)
        self.save_trajectory_srv = self.create_service(Trigger, '/save_trajectory', self.save_trajectory_callback)

        if self.visualization_clear_on_start:
            self.publish_startup_clear_messages()
            self.startup_visualization_clear_timer = self.create_timer(
                0.2,
                self.clear_startup_visualization_callback,
            )

        # [추가] 누적된 맵을 주기적으로 발행하기 위한 타이머
        if self.enable_mapping:
            self.map_publish_timer = self.create_timer(2.0, self.publish_map_callback) # 2초마다 맵 발행
            if self.map_clear_on_start:
                self.startup_map_clear_timer = self.create_timer(0.5, self.clear_startup_map_callback)

    def _init_metrics_logger(self):
        if not self.metrics_enabled:
            return

        try:
            if not self.metrics_csv_path:
                filename = f"superpoint_slam_metrics_{time.strftime('%Y%m%d_%H%M%S')}.csv"
                self.metrics_csv_path = os.path.join(os.path.expanduser('~'), '.ros', filename)

            self.metrics_csv_path = os.path.expanduser(self.metrics_csv_path)
            metrics_dir = os.path.dirname(self.metrics_csv_path)
            if metrics_dir:
                os.makedirs(metrics_dir, exist_ok=True)

            file_exists = os.path.exists(self.metrics_csv_path)
            self.metrics_file = open(self.metrics_csv_path, 'a', newline='')
            self.metrics_writer = csv.DictWriter(self.metrics_file, fieldnames=self.metrics_fields)

            if not file_exists or os.path.getsize(self.metrics_csv_path) == 0:
                self.metrics_writer.writeheader()
                self.metrics_file.flush()

            self.get_logger().info(f'성능 로그 CSV 저장: {self.metrics_csv_path}')
        except OSError as exc:
            self.metrics_file = None
            self.metrics_writer = None
            self.get_logger().error(f'성능 로그 CSV를 열 수 없습니다: {exc}')

    def _base_metrics_row(self, raw_camera_time, corrected_camera_time=None):
        now_ns = self.get_clock().now().nanoseconds
        frame_age_sec = ''
        if raw_camera_time > 0:
            frame_age_sec = (now_ns - raw_camera_time) * 1e-9

        return {
            'wall_time_ns': now_ns,
            'frame_stamp_ns': raw_camera_time,
            'corrected_stamp_ns': corrected_camera_time if corrected_camera_time is not None else '',
            'frame_index': self.frame_index,
            'processed': 0,
            'dropped_reason': '',
            'frame_age_sec': frame_age_sec,
            'processing_time_ms': '',
            'keypoints_left': 0,
            'keypoints_right': 0,
            'deep_matcher': getattr(self, 'deep_matcher_name', ''),
            'stereo_matches': 0,
            'stereo_epipolar_error_px': '',
            'valid_depth_points': 0,
            'depth_median_m': '',
            'vins_external_features_published': 0,
            'vins_external_stereo_features': 0,
            'vins_external_rejected_reason': '',
            'temporal_matches': 0,
            'pnp_inliers': 0,
            'pnp_reprojection_error_px': '',
            'essential_inliers': 0,
            'essential_inlier_ratio': '',
            'essential_rotation_deg': '',
            'pnp_rotation_deg': '',
            'rotation_disagreement_deg': '',
            'rotation_source': '',
            'tracking_reference': '',
            'tracking_rejected_references': '',
            'vo_translation_scale': self.vo_translation_scale,
            'motion_translation_m': '',
            'motion_ba_enabled': int(self.motion_ba_enabled),
            'motion_ba_applied': 0,
            'motion_ba_reprojection_error_px': '',
            'sliding_window_ba_enabled': int(self.sliding_window_ba_enabled),
            'sliding_window_ba_applied': 0,
            'sliding_window_ba_mode': '',
            'sliding_window_ba_poses': 0,
            'sliding_window_ba_landmarks': 0,
            'sliding_window_ba_observations': 0,
            'sliding_window_ba_initial_error_px': '',
            'sliding_window_ba_reprojection_error_px': '',
            'sliding_window_ba_correction_m': '',
            'sliding_window_ba_correction_deg': '',
            'imu_samples': 0,
            'tracking_lost': '',
            'vio_updated': 0,
            'consecutive_failures': self.consecutive_failures,
            'keyframe_added': 0,
            'map_points_added': 0,
            'filtered_map_points': 0,
            'map_points': len(self.map_points_dict),
            'loop_candidate_status': '',
            'loop_candidate_count': 0,
            'loop_best_score': '',
            'loop_best_keyframe_id': '',
            'loop_candidates_over_threshold': 0,
            'loop_closure_detected': 0,
            'loop_closure_score': '',
            'loop_closure_keyframe_id': '',
            'loop_closure_inliers': 0,
            'loop_closure_reprojection_error_px': '',
            'pose_graph_optimized': 0,
            'pose_graph_status': '',
            'pose_graph_latest_correction_m': '',
            'pose_graph_latest_correction_deg': '',
            'pose_graph_max_keyframe_correction_m': '',
            'pose_x_m': '',
            'pose_y_m': '',
            'pose_z_m': '',
            'pose_qx': '',
            'pose_qy': '',
            'pose_qz': '',
            'pose_qw': '',
            'calibration_status': self.latest_calibration_status,
            'calibration_warnings': self.latest_calibration_warnings,
        }

    def _metric_float(self, row, key, default=0.0):
        value = row.get(key, default)
        if value == '' or value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def draw_dashboard_graph(self, image, title, values, rect, color, max_hint=None):
        x, y, w, h = rect
        cv2.rectangle(image, (x, y), (x + w, y + h), (70, 70, 70), 1)
        cv2.putText(
            image,
            title,
            (x, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )

        values = list(values)
        if len(values) < 2:
            return

        max_value = max(values)
        if max_hint is not None:
            max_value = max(max_value, max_hint)
        max_value = max(max_value, 1.0)
        step = w / max(1, len(values) - 1)
        points = []
        for index, value in enumerate(values):
            px = int(x + index * step)
            py = int(y + h - (float(value) / max_value) * h)
            points.append((px, py))
        cv2.polylines(image, [np.array(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    def publish_dashboard(self, row):
        if self.dashboard_pub.get_subscription_count() == 0:
            return

        processing_ms = self._metric_float(row, 'processing_time_ms')
        stereo_matches = self._metric_float(row, 'stereo_matches')
        pnp_inliers = self._metric_float(row, 'pnp_inliers')
        self.dashboard_history['processing_time_ms'].append(processing_ms)
        self.dashboard_history['stereo_matches'].append(stereo_matches)
        self.dashboard_history['pnp_inliers'].append(pnp_inliers)

        dashboard = np.full((520, 900, 3), (28, 28, 28), dtype=np.uint8)
        cv2.putText(
            dashboard,
            'Deep VO Dashboard',
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )

        tracking_lost = int(self._metric_float(row, 'tracking_lost', 0.0))
        vio_updated = int(self._metric_float(row, 'vio_updated', 0.0))
        status = 'TRACKING' if vio_updated and not tracking_lost else 'WAIT / LOST'
        status_color = (80, 220, 120) if status == 'TRACKING' else (60, 190, 255)
        fields = [
            ('Frame', row.get('frame_index', '')),
            ('Status', status),
            ('Stereo matches', int(stereo_matches)),
            ('Temporal matches', int(self._metric_float(row, 'temporal_matches'))),
            ('PnP inliers', int(pnp_inliers)),
            ('Reproj px', f"{self._metric_float(row, 'pnp_reprojection_error_px'):.2f}"),
            ('Motion m', f"{self._metric_float(row, 'motion_translation_m'):.2f}"),
            ('Proc ms', f"{processing_ms:.0f}"),
            ('Keyframe', int(self._metric_float(row, 'keyframe_added'))),
            ('Loop', int(self._metric_float(row, 'loop_closure_detected'))),
            ('Map points', int(self._metric_float(row, 'map_points'))),
            ('Calib', row.get('calibration_status', '')),
        ]

        left_x = 28
        top_y = 82
        for index, (label, value) in enumerate(fields):
            col = index // 6
            row_i = index % 6
            x = left_x + col * 320
            y = top_y + row_i * 36
            cv2.putText(dashboard, f'{label}:', (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
            color = status_color if label == 'Status' else (235, 235, 235)
            cv2.putText(dashboard, str(value), (x + 155, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

        dropped_reason = str(row.get('dropped_reason', ''))
        if dropped_reason:
            cv2.putText(
                dashboard,
                f'Drop reason: {dropped_reason}',
                (28, 312),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (70, 200, 255),
                1,
                cv2.LINE_AA,
            )

        self.draw_dashboard_graph(
            dashboard,
            'Processing time (ms)',
            self.dashboard_history['processing_time_ms'],
            (40, 350, 240, 120),
            (80, 180, 255),
            max_hint=1000.0,
        )
        self.draw_dashboard_graph(
            dashboard,
            'Stereo matches',
            self.dashboard_history['stereo_matches'],
            (330, 350, 240, 120),
            (80, 220, 120),
            max_hint=1000.0,
        )
        self.draw_dashboard_graph(
            dashboard,
            'PnP inliers',
            self.dashboard_history['pnp_inliers'],
            (620, 350, 240, 120),
            (255, 210, 80),
            max_hint=700.0,
        )

        msg = self.bridge.cv2_to_imgmsg(dashboard, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.camera_frame_id
        self.dashboard_pub.publish(msg)

    def _write_metrics_row(self, row):
        self.publish_dashboard(row)
        if self.metrics_writer is None:
            return

        self.metrics_writer.writerow(row)
        self.metrics_rows_since_flush += 1
        if self.metrics_rows_since_flush >= self.metrics_flush_every:
            self.metrics_file.flush()
            self.metrics_rows_since_flush = 0

    def destroy_node(self):
        if (
            self.map_save_on_shutdown
            and getattr(self, 'map_points_dict', None)
            and len(self.map_points_dict) > 0
        ):
            try:
                saved_path = self.save_map_to_ply()
                self.get_logger().info(f'종료 전 누적 맵 저장 완료: {saved_path}')
            except OSError as exc:
                self.get_logger().error(f'종료 전 누적 맵 저장 실패: {exc}')

        if (
            self.trajectory_save_on_shutdown
            and getattr(self, 'trajectory_msg', None)
            and len(self.trajectory_msg.poses) > 0
        ):
            try:
                saved_path = self.save_trajectory_to_file()
                self.get_logger().info(f'종료 전 trajectory 저장 완료: {saved_path}')
            except OSError as exc:
                self.get_logger().error(f'종료 전 trajectory 저장 실패: {exc}')

        if self.metrics_file is not None:
            self.metrics_file.flush()
            self.metrics_file.close()
            self.metrics_file = None
        super().destroy_node()

    def _reset_vio_system(self, reason=""):
        """Helper function to reset the VIO system to its initial state."""
        self.get_logger().warn(f'🚨 VIO 시스템을 초기화합니다. 이유: {reason}')
        
        # GTSAM-related reset
        self.graph.resize(0)
        self.initial_values.clear()
        self.isam2 = gtsam.ISAM2(self.isam2_params)
        
        # State-related reset
        self.frame_index = 0
        self.last_image_time = None
        self.prev_left_data = None
        self.vins_previous_feature_ids = None
        self.vins_previous_feature_ages = None
        self.vins_previous_right_keypoints = None
        self.consecutive_failures = 0 # Reset failure counter
        self.last_keyframe_pose = None
        self.tracking_frames.clear()
        self.trajectory_msg = Path()
        self.trajectory_msg.header.frame_id = self.world_frame_id
        self.publish_trajectory(clear=True)
        self.keyframes.clear()
        self.pose_graph_edges.clear()
        self.loop_edges.clear()
        self.loop_candidate_window.clear()
        self.loop_window_next_index = 0
        self.loop_candidate_descriptor_matrix = None
        self.last_pose_graph_status = {}
        self.last_loop_candidate_status = {}
        self.publish_loop_markers(clear=True)
        
        # Reset to initial pose, velocity, and bias
        self.current_pose = gtsam.Pose3()
        self.output_pose_residual = gtsam.Pose3()
        self.output_pose_smoothing_remaining = 0
        self.current_velocity = np.zeros(3)
        self.last_vo_translation = None
        self.current_bias = gtsam.imuBias.ConstantBias()
        self.imu_preintegrator.resetIntegrationAndSetBias(self.current_bias)

        # [추가] 누적된 맵 포인트 초기화
        if self.enable_mapping:
            if self.map_clear_on_reset:
                self.clear_map_points()
                self.get_logger().info("누적된 맵 포인트를 초기화했습니다.")
            else:
                self.get_logger().warn(
                    'VO 상태는 초기화했지만 누적 맵은 유지합니다. '
                    '맵을 지우려면 /clear_map 서비스를 호출하세요.',
                    throttle_duration_sec=5.0
                )
                self.publish_map_callback()

    def imu_callback(self, msg):
        t = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
        self.imu_buffer.append((t, msg))

    def clear_startup_map_callback(self):
        self.clear_map_points()
        self.publish_camera_point_cloud(
            np.empty((0, 3), dtype=np.float32),
            self.get_clock().now().to_msg()
        )
        timer = getattr(self, 'startup_map_clear_timer', None)
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
            self.startup_map_clear_timer = None

    def clear_startup_visualization_callback(self):
        if self.trajectory_msg.poses:
            self.stop_startup_visualization_clear_timer()
            return

        self.publish_startup_clear_messages()
        self.startup_clear_count += 1

        if self.startup_clear_count < self.visualization_startup_clear_repeats:
            return

        self.stop_startup_visualization_clear_timer()

    def stop_startup_visualization_clear_timer(self):
        timer = getattr(self, 'startup_visualization_clear_timer', None)
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
            self.startup_visualization_clear_timer = None

    def publish_startup_clear_messages(self):
        stamp = self.get_clock().now().to_msg()
        self.publish_trajectory(clear=True, stamp=stamp)
        self.publish_loop_markers(clear=True)
        self.publish_camera_point_cloud(
            np.empty((0, 3), dtype=np.float32),
            stamp,
        )
        if self.enable_mapping:
            self.publish_map_callback(clear=True)

    def publish_map_callback(self, clear=False):
        """누적된 맵 포인트 클라우드를 발행하는 콜백 함수."""
        if not self.enable_mapping:
            return

        # 포인트가 없거나 clear=True이면 빈 클라우드를 발행하여 RViz에서 맵을 지운다.
        if clear or not self.map_points_dict:
            points_to_publish = np.empty((0, 3), dtype=np.float32)
        else:
            # 딕셔너리에서 포인트들을 numpy 배열로 변환
            points_to_publish = np.array(list(self.map_points_dict.values()), dtype=np.float32)

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.world_frame_id
        
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)
        ]
        
        pc2_msg = PointCloud2(
            header=header, height=1, width=points_to_publish.shape[0], is_dense=True,
            is_bigendian=False, fields=fields, point_step=12, row_step=12 * points_to_publish.shape[0],
            data=points_to_publish.tobytes()
        )
        self.world_point_cloud_pub.publish(pc2_msg)
        
        if not clear and points_to_publish.shape[0] > 0:
            self.get_logger().info(f'누적 맵 발행 완료 ({points_to_publish.shape[0]} points)', throttle_duration_sec=5.0)

    def clear_map_points(self):
        self.map_points_dict.clear()
        self.last_keyframe_pose = None
        self.keyframe_count = 0
        self.keyframes.clear()
        self.pose_graph_edges.clear()
        self.loop_edges.clear()
        self.loop_candidate_window.clear()
        self.loop_window_next_index = 0
        self.loop_candidate_descriptor_matrix = None
        self.last_pose_graph_status = {}
        self.last_loop_candidate_status = {}
        self.publish_loop_markers(clear=True)
        self.publish_map_callback(clear=True)

    def clear_map_callback(self, request, response):
        if not self.enable_mapping:
            response.success = False
            response.message = 'Mapping is disabled.'
            return response

        self.clear_map_points()
        response.success = True
        response.message = 'Cleared accumulated map.'
        return response

    def save_map_callback(self, request, response):
        if not self.enable_mapping:
            response.success = False
            response.message = 'Mapping is disabled.'
            return response
        if not self.map_points_dict:
            response.success = False
            response.message = 'Map is empty.'
            return response

        try:
            saved_path = self.save_map_to_ply()
        except OSError as exc:
            response.success = False
            response.message = f'Failed to save map: {exc}'
            return response

        response.success = True
        response.message = f'Saved map to {saved_path}'
        return response

    def save_map_to_ply(self):
        points = np.array(list(self.map_points_dict.values()), dtype=np.float32)
        save_dir = os.path.expanduser(self.map_save_directory)
        os.makedirs(save_dir, exist_ok=True)
        filename = f"ocams_stereo_map_{time.strftime('%Y%m%d_%H%M%S')}.ply"
        save_path = os.path.join(save_dir, filename)

        with open(save_path, 'w', encoding='utf-8') as map_file:
            map_file.write('ply\n')
            map_file.write('format ascii 1.0\n')
            map_file.write(f'element vertex {points.shape[0]}\n')
            map_file.write('property float x\n')
            map_file.write('property float y\n')
            map_file.write('property float z\n')
            map_file.write('end_header\n')
            for point in points:
                map_file.write(f'{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n')

        return save_path

    def save_trajectory_callback(self, request, response):
        if not self.trajectory_msg.poses:
            response.success = False
            response.message = 'Trajectory is empty.'
            return response

        try:
            saved_path = self.save_trajectory_to_file()
        except OSError as exc:
            response.success = False
            response.message = f'Failed to save trajectory: {exc}'
            return response

        response.success = True
        response.message = f'Saved trajectory to {saved_path}'
        return response

    def save_trajectory_to_file(self):
        save_dir = os.path.expanduser(self.trajectory_save_directory)
        os.makedirs(save_dir, exist_ok=True)
        fmt = self.trajectory_save_format.lower()
        if fmt not in ('tum', 'csv'):
            fmt = 'tum'

        filename = f"ocams_stereo_trajectory_{time.strftime('%Y%m%d_%H%M%S')}.{fmt}"
        save_path = os.path.join(save_dir, filename)

        with open(save_path, 'w', encoding='utf-8') as traj_file:
            if fmt == 'csv':
                traj_file.write('timestamp_sec,x,y,z,qx,qy,qz,qw\n')

            for pose_stamped in self.trajectory_msg.poses:
                stamp = pose_stamped.header.stamp
                timestamp_sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9
                pose = pose_stamped.pose
                row = (
                    timestamp_sec,
                    pose.position.x,
                    pose.position.y,
                    pose.position.z,
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,
                )
                if fmt == 'csv':
                    traj_file.write(
                        f'{row[0]:.9f},{row[1]:.9f},{row[2]:.9f},{row[3]:.9f},'
                        f'{row[4]:.9f},{row[5]:.9f},{row[6]:.9f},{row[7]:.9f}\n'
                    )
                else:
                    traj_file.write(
                        f'{row[0]:.9f} {row[1]:.9f} {row[2]:.9f} {row[3]:.9f} '
                        f'{row[4]:.9f} {row[5]:.9f} {row[6]:.9f} {row[7]:.9f}\n'
                    )

        return save_path

    def filter_map_points(self, points_cam):
        if points_cam.shape[0] == 0:
            return points_cam

        points_cam = np.asarray(points_cam, dtype=np.float32)
        mask = np.isfinite(points_cam).all(axis=1)

        z = points_cam[:, 2]
        mask &= z >= self.map_min_depth
        if self.map_max_depth > 0.0:
            mask &= z <= self.map_max_depth
        if self.map_max_abs_x > 0.0:
            mask &= np.abs(points_cam[:, 0]) <= self.map_max_abs_x
        if self.map_max_abs_y > 0.0:
            mask &= np.abs(points_cam[:, 1]) <= self.map_max_abs_y

        return points_cam[mask]

    def publish_camera_point_cloud(self, points_cam, stamp):
        points_cam = np.asarray(points_cam, dtype=np.float32)
        if points_cam.size == 0:
            points_cam = np.empty((0, 3), dtype=np.float32)
        else:
            points_cam = points_cam.reshape((-1, 3))

        header = Header()
        header.stamp = stamp
        header.frame_id = self.camera_frame_id
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)
        ]
        pc2_msg = PointCloud2(
            header=header,
            height=1,
            width=points_cam.shape[0],
            is_dense=True,
            is_bigendian=False,
            fields=fields,
            point_step=12,
            row_step=12 * points_cam.shape[0],
            data=np.asarray(points_cam, dtype=np.float32).tobytes()
        )
        self.point_cloud_pub.publish(pc2_msg)

    def check_vision_motion_gate(self, vision_rel_pose, corrected_camera_time):
        if vision_rel_pose is None or self.last_image_time is None:
            return False, '', 0.0, 0.0, 0.0

        R_rel = np.asarray(vision_rel_pose.get('R'), dtype=np.float64)
        t_rel = np.asarray(vision_rel_pose.get('t'), dtype=np.float64).reshape(3)
        if not np.isfinite(R_rel).all() or not np.isfinite(t_rel).all():
            return True, 'vision_only_invalid_motion', float('inf'), float('inf'), float('inf')

        translation = float(np.linalg.norm(t_rel))
        try:
            rotation_deg = float(np.degrees(R_scipy.from_matrix(R_rel).magnitude()))
        except ValueError:
            return True, 'vision_only_invalid_rotation', translation, float('inf'), float('inf')

        dt = max(1e-6, (corrected_camera_time - self.last_image_time) * 1e-9)
        velocity = translation / dt

        translation_limit = self.vo_max_translation_per_frame
        if translation_limit > 0.0 and self.vo_translation_gate_nominal_dt > 0.0:
            frame_gap = max(1.0, dt / self.vo_translation_gate_nominal_dt)
            translation_limit *= frame_gap

        if translation_limit > 0.0 and translation > translation_limit:
            return True, 'vision_only_translation_jump', translation, rotation_deg, velocity
        if self.vo_max_rotation_per_frame_deg > 0.0 and rotation_deg > self.vo_max_rotation_per_frame_deg:
            return True, 'vision_only_rotation_jump', translation, rotation_deg, velocity
        if self.vo_max_velocity_mps > 0.0 and velocity > self.vo_max_velocity_mps:
            return True, 'vision_only_velocity_jump', translation, rotation_deg, velocity

        if self.vo_require_forward_motion and translation > self.vo_direction_gate_min_translation:
            forward_fraction = float(t_rel[2] / max(translation, 1.0e-9))
            if forward_fraction < self.vo_min_forward_fraction:
                return True, 'vision_only_non_forward_motion', translation, rotation_deg, velocity

        if (
            self.vo_max_direction_change_deg > 0.0
            and self.last_vo_translation is not None
            and translation > self.vo_direction_gate_min_translation
        ):
            last_t = np.asarray(self.last_vo_translation, dtype=np.float64).reshape(3)
            last_norm = float(np.linalg.norm(last_t))
            if last_norm > self.vo_direction_gate_min_translation:
                cos_angle = float(np.dot(last_t, t_rel) / (last_norm * translation))
                cos_angle = max(-1.0, min(1.0, cos_angle))
                direction_change_deg = float(np.degrees(np.arccos(cos_angle)))
                if direction_change_deg > self.vo_max_direction_change_deg:
                    return True, 'vision_only_direction_jump', translation, rotation_deg, velocity

        return False, '', translation, rotation_deg, velocity

    def apply_straight_motion_filter(self, vision_rel_pose):
        if not self.vo_straight_filter_enabled or vision_rel_pose is None:
            return vision_rel_pose

        R_rel = np.asarray(vision_rel_pose.get('R'), dtype=np.float64)
        t_rel = np.asarray(vision_rel_pose.get('t'), dtype=np.float64).reshape(3)
        if not np.isfinite(R_rel).all() or not np.isfinite(t_rel).all():
            return vision_rel_pose

        translation = float(np.linalg.norm(t_rel))
        if translation < self.vo_straight_filter_min_translation:
            return vision_rel_pose

        forward_fraction = float(t_rel[2] / max(translation, 1.0e-9))
        lateral_fraction = float(abs(t_rel[0]) / max(translation, 1.0e-9))
        if (
            forward_fraction < self.vo_straight_filter_min_forward_fraction
            or lateral_fraction > self.vo_straight_filter_lateral_fraction
        ):
            return vision_rel_pose

        try:
            rotvec = R_scipy.from_matrix(R_rel).as_rotvec()
        except ValueError:
            return vision_rel_pose

        # In the optical camera frame, vehicle yaw is mostly rotation around
        # camera y. Suppress only tiny yaw/lateral jitter during mostly straight
        # motion; real curve rotations exceed the deadband and pass through.
        yaw_deg = float(np.degrees(rotvec[1]))
        if abs(yaw_deg) > self.vo_straight_filter_yaw_deadband_deg:
            return vision_rel_pose

        damping = self.vo_straight_filter_damping
        filtered_t = t_rel.copy()
        filtered_t[0] *= damping
        filtered_rotvec = rotvec.copy()
        filtered_rotvec[1] *= damping
        filtered_R = R_scipy.from_rotvec(filtered_rotvec).as_matrix()
        return {'R': filtered_R, 't': filtered_t}

    def compute_reprojection_error(self, obj_pts, img_pts, rvec, tvec, camera_matrix, dist_coeffs):
        if len(obj_pts) == 0:
            return None

        projected_pts, _ = cv2.projectPoints(
            obj_pts,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs
        )
        projected_pts = projected_pts.reshape(-1, 2)
        errors = np.linalg.norm(projected_pts - img_pts, axis=1)
        return float(np.mean(errors))

    def refine_motion_ba(self, obj_pts, img_pts, rvec, tvec, camera_matrix, dist_coeffs):
        """Refine only the current relative pose while keeping 3D points fixed."""
        if not self.motion_ba_enabled or len(obj_pts) < self.motion_ba_min_inliers:
            return False, rvec, tvec, None

        if not hasattr(cv2, 'solvePnPRefineLM'):
            self.get_logger().warn(
                'OpenCV solvePnPRefineLM is unavailable; skipping Motion BA.',
                throttle_duration_sec=5.0
            )
            return False, rvec, tvec, None

        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT,
            self.motion_ba_max_iterations,
            self.motion_ba_epsilon
        )
        refined_rvec, refined_tvec = cv2.solvePnPRefineLM(
            obj_pts.astype(np.float64),
            img_pts.astype(np.float64),
            camera_matrix.astype(np.float64),
            dist_coeffs.astype(np.float64),
            rvec.astype(np.float64).copy(),
            tvec.astype(np.float64).copy(),
            criteria=criteria
        )
        refined_error = self.compute_reprojection_error(
            obj_pts,
            img_pts,
            refined_rvec,
            refined_tvec,
            camera_matrix,
            dist_coeffs
        )
        return True, refined_rvec, refined_tvec, refined_error

    def estimate_essential_rotation(self, reference_pts, current_pts, camera_matrix):
        if not self.rotation_check_enabled or len(reference_pts) < 8:
            return None

        try:
            essential, mask = cv2.findEssentialMat(
                reference_pts.astype(np.float64),
                current_pts.astype(np.float64),
                camera_matrix.astype(np.float64),
                method=cv2.RANSAC,
                prob=0.999,
                threshold=self.rotation_check_max_epipolar_error_px,
            )
            if essential is None:
                return None
            if essential.ndim == 2 and essential.shape[0] > 3:
                essential = essential[:3, :3]
            recovered, rotation_ref_current, _, pose_mask = cv2.recoverPose(
                essential,
                reference_pts.astype(np.float64),
                current_pts.astype(np.float64),
                camera_matrix.astype(np.float64),
                mask=mask,
            )
        except cv2.error:
            return None

        essential_inliers = int(recovered)
        inlier_ratio = float(essential_inliers / max(1, len(reference_pts)))
        if (
            essential_inliers < self.rotation_check_min_inliers
            or inlier_ratio < self.rotation_check_min_inlier_ratio
        ):
            return {
                'accepted': False,
                'inliers': essential_inliers,
                'inlier_ratio': inlier_ratio,
                'R_rel': None,
            }

        # OpenCV returns the transform from reference camera coordinates to
        # current camera coordinates. The VO pose convention stores the inverse
        # camera motion used by the existing PnP path.
        return {
            'accepted': True,
            'inliers': essential_inliers,
            'inlier_ratio': inlier_ratio,
            'R_rel': rotation_ref_current.T,
        }

    def apply_rotation_consistency_check(self, R_rel, reference_pts, current_pts, camera_matrix):
        stats = {
            'essential_inliers': 0,
            'essential_inlier_ratio': '',
            'essential_rotation_deg': '',
            'pnp_rotation_deg': '',
            'rotation_disagreement_deg': '',
            'rotation_source': 'pnp',
        }
        try:
            stats['pnp_rotation_deg'] = float(
                np.degrees(R_scipy.from_matrix(R_rel).magnitude())
            )
        except ValueError:
            return R_rel, stats

        essential_result = self.estimate_essential_rotation(
            reference_pts,
            current_pts,
            camera_matrix,
        )
        if essential_result is None:
            return R_rel, stats

        stats['essential_inliers'] = int(essential_result['inliers'])
        stats['essential_inlier_ratio'] = float(essential_result['inlier_ratio'])
        if not essential_result.get('accepted') or essential_result.get('R_rel') is None:
            return R_rel, stats

        R_essential = np.asarray(essential_result['R_rel'], dtype=np.float64)
        try:
            essential_rotation_deg = float(
                np.degrees(R_scipy.from_matrix(R_essential).magnitude())
            )
            disagreement_deg = float(
                np.degrees(R_scipy.from_matrix(R_rel.T @ R_essential).magnitude())
            )
        except ValueError:
            return R_rel, stats

        stats['essential_rotation_deg'] = essential_rotation_deg
        stats['rotation_disagreement_deg'] = disagreement_deg
        if (
            self.rotation_check_replace_with_essential
            and disagreement_deg >= self.rotation_check_disagreement_deg
        ):
            stats['rotation_source'] = 'essential'
            return R_essential, stats

        return R_rel, stats

    def is_rotation_consistent_candidate(self, result):
        if not self.rotation_check_reject_inconsistent:
            return True, ''

        rotation_stats = result.get('rotation_stats', {})
        disagreement = rotation_stats.get('rotation_disagreement_deg')
        if disagreement == '' or disagreement is None:
            return True, ''

        try:
            disagreement = float(disagreement)
        except (TypeError, ValueError):
            return True, ''

        if disagreement <= self.rotation_check_reject_disagreement_deg:
            return True, ''

        essential_inliers = int(rotation_stats.get('essential_inliers', 0))
        essential_ratio = rotation_stats.get('essential_inlier_ratio')
        try:
            essential_ratio = float(essential_ratio)
        except (TypeError, ValueError):
            essential_ratio = 0.0

        if (
            essential_inliers >= self.rotation_check_min_inliers
            and essential_ratio >= self.rotation_check_min_inlier_ratio
        ):
            return False, f'rotation_disagreement:{disagreement:.1f}deg'

        return True, ''

    def estimate_reference_pnp(self, reference_left_data, current_left_data, camera_matrix, dist_coeffs):
        matches = self.match_deep(reference_left_data, current_left_data)
        match_count = int(np.sum(matches > -1))
        if match_count < 8:
            return None

        valid_matches = matches > -1
        reference_2d_all = reference_left_data['keypoints'][0].detach().cpu().numpy()[valid_matches]
        current_2d_all = current_left_data['keypoints'][0].detach().cpu().numpy()[matches[valid_matches]]
        reference_3d = reference_left_data['points_3d'][valid_matches]
        valid_3d = ~np.isnan(reference_3d[:, 0])
        obj_pts = reference_3d[valid_3d]
        img_pts = current_2d_all[valid_3d]
        if len(obj_pts) < 8:
            return None

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            camera_matrix,
            dist_coeffs,
            reprojectionError=self.pnp_reprojection_error_px,
            iterationsCount=self.pnp_iterations,
            confidence=self.pnp_confidence,
        )
        if not success or inliers is None:
            return None

        inlier_indices = inliers.reshape(-1)
        inlier_count = int(len(inlier_indices))
        reprojection_error = self.compute_reprojection_error(
            obj_pts[inlier_indices],
            img_pts[inlier_indices],
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )
        (
            motion_ba_applied,
            rvec,
            tvec,
            motion_ba_reprojection_error,
        ) = self.refine_motion_ba(
            obj_pts[inlier_indices],
            img_pts[inlier_indices],
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )
        if motion_ba_applied:
            reprojection_error = motion_ba_reprojection_error

        R_pnp, _ = cv2.Rodrigues(rvec)
        R_rel = R_pnp.T
        R_rel, rotation_stats = self.apply_rotation_consistency_check(
            R_rel,
            reference_2d_all,
            current_2d_all,
            camera_matrix,
        )
        t_rel = (-R_pnp.T @ tvec).flatten() * self.vo_translation_scale
        return {
            'R': R_rel,
            't': t_rel,
            'matches': match_count,
            'inliers': inlier_count,
            'reprojection_error': reprojection_error,
            'motion_ba_applied': motion_ba_applied,
            'motion_ba_reprojection_error': motion_ba_reprojection_error,
            'rotation_stats': rotation_stats,
        }

    def relative_pose_to_gtsam(self, relative_pose):
        return gtsam.Pose3(
            gtsam.Rot3(relative_pose['R']),
            gtsam.Point3(
                float(relative_pose['t'][0]),
                float(relative_pose['t'][1]),
                float(relative_pose['t'][2]),
            ),
        )

    def pose_to_rt(self, pose):
        return (
            np.asarray(pose.rotation().matrix(), dtype=np.float64),
            np.array([float(pose.x()), float(pose.y()), float(pose.z())], dtype=np.float64),
        )

    def rt_to_pose(self, rotation_matrix, translation):
        return gtsam.Pose3(
            gtsam.Rot3(rotation_matrix),
            gtsam.Point3(
                float(translation[0]),
                float(translation[1]),
                float(translation[2]),
            ),
        )

    def collect_sliding_window_observations(self, current_left_data):
        if not self.tracking_frames:
            return None, None

        current_keypoints = current_left_data['keypoints'][0].detach().cpu().numpy()
        world_points = []
        image_points = []
        used_current_indices = set()
        for reference in reversed(self.tracking_frames):
            reference_left = reference.get('left_data')
            reference_pose = reference.get('pose')
            if reference_left is None or reference_pose is None:
                continue

            matches = self.match_deep(reference_left, current_left_data)
            valid_matches = matches > -1
            if int(np.sum(valid_matches)) < 8:
                continue

            reference_3d = reference_left['points_3d'][valid_matches]
            current_indices = matches[valid_matches]
            current_2d = current_keypoints[current_indices]
            valid_3d = np.isfinite(reference_3d).all(axis=1)
            reference_3d = reference_3d[valid_3d]
            current_2d = current_2d[valid_3d]
            current_indices = current_indices[valid_3d]
            if reference_3d.shape[0] < 8:
                continue

            unique_mask = np.array(
                [int(index) not in used_current_indices for index in current_indices],
                dtype=bool,
            )
            reference_3d = reference_3d[unique_mask]
            current_2d = current_2d[unique_mask]
            current_indices = current_indices[unique_mask]
            if reference_3d.shape[0] < 8:
                continue

            max_obs = self.sliding_window_ba_max_observations_per_frame
            if reference_3d.shape[0] > max_obs:
                selected = np.linspace(0, reference_3d.shape[0] - 1, max_obs).astype(np.int32)
                reference_3d = reference_3d[selected]
                current_2d = current_2d[selected]
                current_indices = current_indices[selected]

            R_world_ref, t_world_ref = self.pose_to_rt(reference_pose)
            reference_world = (R_world_ref @ reference_3d.T).T + t_world_ref
            world_points.append(reference_world)
            image_points.append(current_2d)
            used_current_indices.update(int(index) for index in current_indices)

        if not world_points:
            return None, None

        return (
            np.vstack(world_points).astype(np.float64),
            np.vstack(image_points).astype(np.float64),
        )

    def project_world_points(self, world_points, rotation_matrix, translation):
        points_cam = (rotation_matrix.T @ (world_points - translation).T).T
        z = points_cam[:, 2]
        valid = z > 1.0e-6
        projected = np.empty((world_points.shape[0], 2), dtype=np.float64)
        projected[:, 0] = self.fx * points_cam[:, 0] / np.maximum(z, 1.0e-6) + self.cx
        projected[:, 1] = self.fy * points_cam[:, 1] / np.maximum(z, 1.0e-6) + self.cy
        return projected, valid

    def collect_joint_bundle_tracks(self, current_left_data, initial_pose):
        frames = list(self.tracking_frames)
        frames.append({
            'frame_index': self.frame_index,
            'left_data': current_left_data,
            'pose': self.copy_pose(initial_pose),
        })
        if len(frames) < 3:
            return None

        anchor = frames[0]
        anchor_left = anchor.get('left_data')
        anchor_pose = anchor.get('pose')
        if anchor_left is None or anchor_pose is None:
            return None

        anchor_points = np.asarray(anchor_left.get('points_3d'), dtype=np.float64)
        anchor_keypoints = anchor_left['keypoints'][0].detach().cpu().numpy()
        valid_anchor_indices = np.where(np.isfinite(anchor_points).all(axis=1))[0]
        if valid_anchor_indices.size < self.sliding_window_ba_joint_max_landmarks:
            selected_anchor_indices = valid_anchor_indices
        else:
            selected = np.linspace(
                0,
                valid_anchor_indices.size - 1,
                self.sliding_window_ba_joint_max_landmarks,
            ).astype(np.int32)
            selected_anchor_indices = valid_anchor_indices[selected]

        frame_matches = [None]
        for frame in frames[1:]:
            frame_matches.append(self.match_deep(anchor_left, frame['left_data']))

        tracks = []
        for anchor_index in selected_anchor_indices:
            observations = [(0, anchor_keypoints[int(anchor_index)])]
            for frame_index, matches in enumerate(frame_matches[1:], start=1):
                matched_index = int(matches[int(anchor_index)])
                if matched_index < 0:
                    continue
                keypoints = frames[frame_index]['left_data']['keypoints'][0].detach().cpu().numpy()
                observations.append((frame_index, keypoints[matched_index]))
            if len(observations) >= self.sliding_window_ba_joint_min_track_observations:
                tracks.append((int(anchor_index), observations))

        if len(tracks) < 8:
            return None

        anchor_R, anchor_t = self.pose_to_rt(anchor_pose)
        landmark_camera = anchor_points[[track[0] for track in tracks]]
        landmark_world = (anchor_R @ landmark_camera.T).T + anchor_t
        return frames, tracks, landmark_world

    def refine_joint_sliding_window_ba(self, current_left_data, initial_pose):
        if not self.sliding_window_ba_joint_enabled:
            return False, initial_pose, {'mode': 'current_pose'}
        if self.frame_index % self.sliding_window_ba_joint_interval != 0:
            return False, initial_pose, {'mode': 'current_pose'}

        bundle = self.collect_joint_bundle_tracks(current_left_data, initial_pose)
        if bundle is None:
            return False, initial_pose, {'mode': 'joint', 'rejected_reason': 'insufficient_tracks'}
        frames, tracks, initial_landmarks = bundle

        initial_poses = [self.copy_pose(frame['pose']) for frame in frames]
        pose_params = []
        for pose in initial_poses[1:]:
            rotation, translation = self.pose_to_rt(pose)
            pose_params.extend(R_scipy.from_matrix(rotation).as_rotvec())
            pose_params.extend(translation)
        pose_param_count = len(pose_params)
        initial_params = np.hstack((pose_params, initial_landmarks.reshape(-1)))
        rot_sigma = np.radians(self.sliding_window_ba_pose_prior_rotation_sigma_deg)
        trans_sigma = self.sliding_window_ba_pose_prior_translation_sigma
        landmark_sigma = self.sliding_window_ba_landmark_prior_sigma

        observations = []
        for landmark_index, (_, track_observations) in enumerate(tracks):
            for frame_index, image_point in track_observations:
                observations.append((frame_index, landmark_index, np.asarray(image_point, dtype=np.float64)))

        def unpack(params):
            poses = [initial_poses[0]]
            offset = 0
            for _ in initial_poses[1:]:
                rotation = R_scipy.from_rotvec(params[offset:offset + 3]).as_matrix()
                translation = params[offset + 3:offset + 6]
                poses.append(self.rt_to_pose(rotation, translation))
                offset += 6
            landmarks = params[pose_param_count:].reshape((-1, 3))
            return poses, landmarks

        def reprojection_residuals(poses, landmarks):
            residual = []
            for frame_index, landmark_index, image_point in observations:
                rotation, translation = self.pose_to_rt(poses[frame_index])
                projected, valid = self.project_world_points(
                    landmarks[landmark_index:landmark_index + 1],
                    rotation,
                    translation,
                )
                if not valid[0]:
                    residual.extend((1000.0, 1000.0))
                else:
                    residual.extend(projected[0] - image_point)
            return np.asarray(residual, dtype=np.float64)

        initial_reprojection = reprojection_residuals(initial_poses, initial_landmarks).reshape((-1, 2))
        initial_errors = np.linalg.norm(initial_reprojection, axis=1)
        initial_error = float(np.mean(initial_errors))
        if (
            self.sliding_window_ba_observation_gate_px > 0.0
            and float(np.percentile(initial_errors, 90)) > self.sliding_window_ba_observation_gate_px
        ):
            return False, initial_pose, {
                'mode': 'joint',
                'poses': len(frames),
                'landmarks': len(tracks),
                'observations': len(observations),
                'initial_error': initial_error,
                'rejected_reason': 'high_initial_track_error',
            }

        def residuals(params):
            poses, landmarks = unpack(params)
            reprojection = reprojection_residuals(poses, landmarks)
            pose_prior = (params[:pose_param_count] - initial_params[:pose_param_count]).copy()
            for offset in range(0, pose_param_count, 6):
                pose_prior[offset:offset + 3] /= rot_sigma
                pose_prior[offset + 3:offset + 6] /= trans_sigma
            landmark_prior = (
                params[pose_param_count:] - initial_params[pose_param_count:]
            ) / landmark_sigma
            return np.hstack((reprojection, pose_prior, landmark_prior))

        residual_count = 2 * len(observations) + pose_param_count + 3 * len(tracks)
        parameter_count = pose_param_count + 3 * len(tracks)
        jacobian_sparsity = lil_matrix(
            (residual_count, parameter_count), dtype=np.int8
        )
        for observation_index, (frame_index, landmark_index, _) in enumerate(observations):
            row = 2 * observation_index
            if frame_index > 0:
                pose_offset = (frame_index - 1) * 6
                jacobian_sparsity[row:row + 2, pose_offset:pose_offset + 6] = 1
            landmark_offset = pose_param_count + landmark_index * 3
            jacobian_sparsity[row:row + 2, landmark_offset:landmark_offset + 3] = 1

        prior_offset = 2 * len(observations)
        for parameter_index in range(pose_param_count):
            jacobian_sparsity[prior_offset + parameter_index, parameter_index] = 1
        landmark_prior_offset = prior_offset + pose_param_count
        for landmark_parameter in range(3 * len(tracks)):
            parameter_index = pose_param_count + landmark_parameter
            jacobian_sparsity[
                landmark_prior_offset + landmark_parameter, parameter_index
            ] = 1

        try:
            result = least_squares(
                residuals,
                initial_params,
                loss='huber',
                f_scale=self.sliding_window_ba_huber_loss_px,
                max_nfev=self.sliding_window_ba_max_iterations,
                jac_sparsity=jacobian_sparsity.tocsr(),
                x_scale='jac',
            )
        except Exception as exc:
            self.get_logger().warn(f'Joint sliding-window BA failed: {exc}', throttle_duration_sec=5.0)
            return False, initial_pose, {'mode': 'joint', 'observations': len(observations)}

        optimized_poses, optimized_landmarks = unpack(result.x)
        optimized_reprojection = reprojection_residuals(
            optimized_poses,
            optimized_landmarks,
        ).reshape((-1, 2))
        reprojection_error = float(np.mean(np.linalg.norm(optimized_reprojection, axis=1)))
        optimized_current = optimized_poses[-1]
        correction_m, correction_deg = self.pose_correction_stats(initial_pose, optimized_current)
        improvement_px = initial_error - reprojection_error
        required_improvement_px = max(
            self.sliding_window_ba_min_error_improvement_px,
            initial_error * self.sliding_window_ba_min_error_improvement_ratio,
        )
        stats = {
            'mode': 'joint',
            'poses': len(frames),
            'landmarks': len(tracks),
            'observations': len(observations),
            'initial_error': initial_error,
            'reprojection_error': reprojection_error,
            'correction_m': correction_m,
            'correction_deg': correction_deg,
        }
        if correction_m > self.sliding_window_ba_max_correction_m > 0.0:
            stats['rejected_reason'] = 'translation_correction'
            return False, initial_pose, stats
        if correction_deg > self.sliding_window_ba_max_correction_deg > 0.0:
            stats['rejected_reason'] = 'rotation_correction'
            return False, initial_pose, stats
        if reprojection_error > self.sliding_window_ba_max_reprojection_error_px > 0.0:
            stats['rejected_reason'] = 'high_reprojection_error'
            return False, initial_pose, stats
        if improvement_px < required_improvement_px:
            stats['rejected_reason'] = 'insufficient_improvement'
            return False, initial_pose, stats

        for frame, optimized_pose in zip(list(self.tracking_frames)[1:], optimized_poses[1:-1]):
            frame['pose'] = self.copy_pose(optimized_pose)
        return True, optimized_current, stats

    def refine_sliding_window_ba(self, current_left_data, initial_pose):
        if not self.sliding_window_ba_enabled:
            return False, initial_pose, {}

        joint_applied, joint_pose, joint_stats = self.refine_joint_sliding_window_ba(
            current_left_data,
            initial_pose,
        )
        if joint_applied:
            return True, joint_pose, joint_stats

        world_points, image_points = self.collect_sliding_window_observations(current_left_data)
        if world_points is None or world_points.shape[0] < self.sliding_window_ba_min_observations:
            return False, initial_pose, {
                'mode': 'current_pose',
                'observations': 0 if world_points is None else int(world_points.shape[0]),
            }

        initial_R, initial_t = self.pose_to_rt(initial_pose)
        initial_rotvec = R_scipy.from_matrix(initial_R).as_rotvec()
        initial_params = np.hstack((initial_rotvec, initial_t))
        rot_sigma = np.radians(self.sliding_window_ba_pose_prior_rotation_sigma_deg)
        trans_sigma = self.sliding_window_ba_pose_prior_translation_sigma
        initial_projected, initial_valid = self.project_world_points(world_points, initial_R, initial_t)
        if not np.any(initial_valid):
            return False, initial_pose, {
                'observations': int(world_points.shape[0]),
                'rejected_reason': 'no_valid_initial_projection',
            }
        if self.sliding_window_ba_observation_gate_px > 0.0:
            initial_errors = np.linalg.norm(initial_projected - image_points, axis=1)
            gated = initial_valid & (initial_errors <= self.sliding_window_ba_observation_gate_px)
            if int(np.sum(gated)) < self.sliding_window_ba_min_observations:
                return False, initial_pose, {
                    'observations': int(np.sum(gated)),
                    'rejected_reason': 'too_few_gated_observations',
                }
            world_points = world_points[gated]
            image_points = image_points[gated]
            initial_projected = initial_projected[gated]
            initial_valid = np.ones(world_points.shape[0], dtype=bool)
        initial_error = float(
            np.mean(np.linalg.norm(initial_projected[initial_valid] - image_points[initial_valid], axis=1))
        )

        def residuals(params):
            rotation_matrix = R_scipy.from_rotvec(params[:3]).as_matrix()
            translation = params[3:6]
            projected, valid = self.project_world_points(world_points, rotation_matrix, translation)
            reprojection = (projected - image_points).reshape(-1)
            if not np.all(valid):
                reprojection = reprojection.copy()
                invalid_pair = np.repeat(~valid, 2)
                reprojection[invalid_pair] = 1000.0
            prior = np.hstack((
                (params[:3] - initial_rotvec) / rot_sigma,
                (translation - initial_t) / trans_sigma,
            ))
            return np.hstack((reprojection, prior))

        try:
            result = least_squares(
                residuals,
                initial_params,
                loss='huber',
                f_scale=self.sliding_window_ba_huber_loss_px,
                max_nfev=self.sliding_window_ba_max_iterations,
            )
        except Exception as exc:
            self.get_logger().warn(f'Sliding-window BA failed: {exc}', throttle_duration_sec=5.0)
            return False, initial_pose, {'observations': int(world_points.shape[0])}

        optimized_R = R_scipy.from_rotvec(result.x[:3]).as_matrix()
        optimized_t = result.x[3:6]
        optimized_pose = self.rt_to_pose(optimized_R, optimized_t)
        correction_m, correction_deg = self.pose_correction_stats(initial_pose, optimized_pose)

        if (
            self.sliding_window_ba_max_correction_m > 0.0
            and correction_m > self.sliding_window_ba_max_correction_m
        ):
            return False, initial_pose, {
                'observations': int(world_points.shape[0]),
                'initial_error': initial_error,
                'correction_m': correction_m,
                'correction_deg': correction_deg,
                'rejected_reason': 'translation_correction',
            }
        if (
            self.sliding_window_ba_max_correction_deg > 0.0
            and correction_deg > self.sliding_window_ba_max_correction_deg
        ):
            return False, initial_pose, {
                'observations': int(world_points.shape[0]),
                'initial_error': initial_error,
                'correction_m': correction_m,
                'correction_deg': correction_deg,
                'rejected_reason': 'rotation_correction',
            }

        projected, valid = self.project_world_points(world_points, optimized_R, optimized_t)
        reprojection_error = float(np.mean(np.linalg.norm(projected[valid] - image_points[valid], axis=1)))
        improvement_px = initial_error - reprojection_error
        required_improvement_px = max(
            self.sliding_window_ba_min_error_improvement_px,
            initial_error * self.sliding_window_ba_min_error_improvement_ratio,
        )
        if (
            self.sliding_window_ba_max_reprojection_error_px > 0.0
            and reprojection_error > self.sliding_window_ba_max_reprojection_error_px
        ):
            return False, initial_pose, {
                'observations': int(world_points.shape[0]),
                'initial_error': initial_error,
                'reprojection_error': reprojection_error,
                'correction_m': correction_m,
                'correction_deg': correction_deg,
                'rejected_reason': 'high_reprojection_error',
            }
        if improvement_px < required_improvement_px:
            return False, initial_pose, {
                'observations': int(world_points.shape[0]),
                'initial_error': initial_error,
                'reprojection_error': reprojection_error,
                'correction_m': correction_m,
                'correction_deg': correction_deg,
                'rejected_reason': 'insufficient_improvement',
            }
        return True, optimized_pose, {
            'mode': 'current_pose',
            'observations': int(world_points.shape[0]),
            'initial_error': initial_error,
            'reprojection_error': reprojection_error,
            'correction_m': correction_m,
            'correction_deg': correction_deg,
        }

    def relative_pose_difference(self, first_pose, second_pose):
        first_t = np.asarray(first_pose['t'], dtype=np.float64).reshape(3)
        second_t = np.asarray(second_pose['t'], dtype=np.float64).reshape(3)
        translation_diff = float(np.linalg.norm(first_t - second_t))

        first_R = np.asarray(first_pose['R'], dtype=np.float64)
        second_R = np.asarray(second_pose['R'], dtype=np.float64)
        rotation_diff_deg = float(
            np.degrees(R_scipy.from_matrix(first_R.T @ second_R).magnitude())
        )
        return translation_diff, rotation_diff_deg

    def is_keyframe_tracking_candidate_consistent(self, previous_result, keyframe_result):
        if previous_result is None or not self.keyframe_tracking_consistency_enabled:
            return True, '', 0.0, 0.0

        try:
            translation_diff, rotation_diff_deg = self.relative_pose_difference(
                previous_result,
                keyframe_result,
            )
        except ValueError:
            return False, 'invalid_rotation', float('inf'), float('inf')

        if (
            self.keyframe_tracking_max_translation_diff > 0.0
            and translation_diff > self.keyframe_tracking_max_translation_diff
        ):
            return False, 'translation_inconsistent', translation_diff, rotation_diff_deg

        if (
            self.keyframe_tracking_max_rotation_diff_deg > 0.0
            and rotation_diff_deg > self.keyframe_tracking_max_rotation_diff_deg
        ):
            return False, 'rotation_inconsistent', translation_diff, rotation_diff_deg

        previous_inliers = max(1, int(previous_result.get('inliers', 0)))
        keyframe_inliers = int(keyframe_result.get('inliers', 0))
        if keyframe_inliers < int(np.ceil(previous_inliers * self.keyframe_tracking_min_inlier_ratio)):
            previous_error = previous_result.get('reprojection_error')
            keyframe_error = keyframe_result.get('reprojection_error')
            if (
                previous_error is None
                or keyframe_error is None
                or not np.isfinite(previous_error)
                or not np.isfinite(keyframe_error)
                or keyframe_error > float(previous_error) * 0.85
            ):
                return False, 'not_better_than_previous', translation_diff, rotation_diff_deg

        return True, '', translation_diff, rotation_diff_deg

    def select_tracking_reference(self, current_left_data, camera_matrix, dist_coeffs):
        candidates = []
        rejected_references = []
        previous_result = None

        if self.prev_left_data is not None:
            result = self.estimate_reference_pnp(
                self.prev_left_data,
                current_left_data,
                camera_matrix,
                dist_coeffs,
            )
            if result is not None:
                result['source'] = 'previous_frame'
                result['absolute_pose'] = None
                rotation_consistent, rotation_reason = self.is_rotation_consistent_candidate(result)
                if rotation_consistent:
                    previous_result = result
                    candidates.append(result)
                else:
                    rejected_references.append(f"previous_frame:{rotation_reason}")

        previous_reprojection_error = (
            previous_result.get('reprojection_error')
            if previous_result is not None
            else None
        )
        previous_is_weak = (
            previous_result is None
            or int(previous_result.get('inliers', 0)) < self.keyframe_tracking_previous_min_inliers
            or (
                self.keyframe_tracking_previous_max_reprojection_error > 0.0
                and previous_reprojection_error is not None
                and previous_reprojection_error > self.keyframe_tracking_previous_max_reprojection_error
            )
        )
        should_try_keyframes = (
            self.keyframe_tracking_enabled
            and self.keyframe_tracking_recent_count > 0
            and (not self.keyframe_tracking_fallback_only or previous_is_weak)
        )
        if should_try_keyframes:
            recent_keyframes = self.keyframes[-self.keyframe_tracking_recent_count:]
            for keyframe in reversed(recent_keyframes):
                reference_left = keyframe.get('left_data')
                if reference_left is None:
                    continue
                result = self.estimate_reference_pnp(
                    reference_left,
                    current_left_data,
                    camera_matrix,
                    dist_coeffs,
                )
                if result is None or result['inliers'] < self.keyframe_tracking_min_inliers:
                    continue
                rotation_consistent, rotation_reason = self.is_rotation_consistent_candidate(result)
                if not rotation_consistent:
                    rejected_references.append(
                        f"keyframe_{int(keyframe['id'])}:{rotation_reason}"
                    )
                    continue
                reference_pose = keyframe.get('optimized_pose') or keyframe.get('pose')
                if reference_pose is None:
                    continue
                absolute_pose = self.copy_pose(reference_pose).compose(
                    self.relative_pose_to_gtsam(result)
                )
                relative_from_current = self.current_pose.between(absolute_pose)
                result['R'] = relative_from_current.rotation().matrix()
                result['t'] = np.array([
                    float(relative_from_current.x()),
                    float(relative_from_current.y()),
                    float(relative_from_current.z()),
                ], dtype=np.float64)
                result['absolute_pose'] = absolute_pose
                result['source'] = f"keyframe_{int(keyframe['id'])}"
                consistent, reason, translation_diff, rotation_diff_deg = (
                    self.is_keyframe_tracking_candidate_consistent(previous_result, result)
                )
                if not consistent:
                    rejected_references.append(
                        f"{result['source']}:{reason}:"
                        f"{translation_diff:.2f}m/{rotation_diff_deg:.1f}deg"
                    )
                    continue
                result['consistency_translation_diff_m'] = translation_diff
                result['consistency_rotation_diff_deg'] = rotation_diff_deg
                candidates.append(result)

        if not candidates:
            return None

        def candidate_score(candidate):
            reproj = candidate.get('reprojection_error')
            if reproj is None or not np.isfinite(reproj):
                reproj = 1.0e6
            source_bonus = 10 if str(candidate.get('source', '')).startswith('keyframe_') else 0
            return (int(candidate['inliers']) + source_bonus, -float(reproj))

        selected = max(candidates, key=candidate_score)
        selected['rejected_references'] = ';'.join(rejected_references)
        return selected

    def copy_pose(self, pose):
        return gtsam.Pose3(
            pose.rotation(),
            gtsam.Point3(float(pose.x()), float(pose.y()), float(pose.z()))
        )

    def pose_to_world_position(self, pose):
        position = np.array([float(pose.x()), float(pose.y()), float(pose.z())])
        if self.publish_base_link_odometry:
            position = self.body_from_optical @ position
        return position

    def keyframe_motion_since_last(self):
        if self.last_keyframe_pose is None:
            return float('inf'), float('inf')

        current_t = np.array([
            float(self.current_pose.x()),
            float(self.current_pose.y()),
            float(self.current_pose.z()),
        ])
        keyframe_t = np.array([
            float(self.last_keyframe_pose.x()),
            float(self.last_keyframe_pose.y()),
            float(self.last_keyframe_pose.z()),
        ])
        translation = float(np.linalg.norm(current_t - keyframe_t))

        R_current = self.current_pose.rotation().matrix()
        R_keyframe = self.last_keyframe_pose.rotation().matrix()
        R_delta = R_keyframe.T @ R_current
        rotation_deg = float(np.degrees(R_scipy.from_matrix(R_delta).magnitude()))
        return translation, rotation_deg

    def should_add_keyframe(self, inlier_count, reprojection_error, epipolar_error, filtered_points):
        if not self.enable_mapping:
            return False, 'mapping_disabled', 0.0, 0.0
        if inlier_count < self.keyframe_min_inliers:
            return False, 'low_pnp_inliers', 0.0, 0.0
        if (
            self.keyframe_max_reprojection_error > 0.0
            and reprojection_error is not None
            and reprojection_error > self.keyframe_max_reprojection_error
        ):
            return False, 'high_reprojection_error', 0.0, 0.0
        if (
            self.keyframe_max_epipolar_error > 0.0
            and epipolar_error is not None
            and epipolar_error > self.keyframe_max_epipolar_error
        ):
            return False, 'high_epipolar_error', 0.0, 0.0
        if filtered_points.shape[0] < self.keyframe_min_points:
            return False, 'not_enough_filtered_points', 0.0, 0.0
        if self.last_keyframe_pose is None:
            return True, 'first_keyframe', float('inf'), float('inf')

        translation, rotation_deg = self.keyframe_motion_since_last()
        if (
            translation >= self.keyframe_min_translation
            or rotation_deg >= self.keyframe_min_rotation_deg
        ):
            return True, 'motion_threshold', translation, rotation_deg

        return False, 'too_close_to_last_keyframe', translation, rotation_deg

    def add_camera_points_to_map(self, points_cam):
        if not self.enable_mapping or points_cam.shape[0] == 0:
            return 0

        return self.add_points_to_map_with_pose(points_cam, self.current_pose)

    def add_points_to_map_with_pose(self, points_cam, pose):
        if not self.enable_mapping or points_cam.shape[0] == 0:
            return 0

        R_world_cam = pose.rotation().matrix()
        t_world_cam = np.array([
            float(pose.x()),
            float(pose.y()),
            float(pose.z()),
        ]).reshape(3, 1)
        points_world = (R_world_cam @ points_cam.T + t_world_cam).T

        if self.publish_base_link_odometry:
            points_world = (self.body_from_optical @ points_world.T).T

        previous_map_size = len(self.map_points_dict)
        for point in points_world:
            voxel_idx = tuple(np.floor(point / self.map_voxel_size).astype(int))
            self.map_points_dict[voxel_idx] = point

        added_voxels = len(self.map_points_dict) - previous_map_size
        self.get_logger().info(
            f'Keyframe #{self.keyframe_count} 맵 누적: '
            f'후보 {points_cam.shape[0]} points, 새 voxel {added_voxels}, '
            f'현재 맵 {len(self.map_points_dict)} points'
        )
        return added_voxels

    def rebuild_map_from_keyframes(self):
        if not self.enable_mapping:
            return

        self.map_points_dict.clear()
        for keyframe in self.keyframes:
            points_cam = keyframe.get('points_cam')
            if points_cam is None or points_cam.shape[0] == 0:
                continue
            pose = keyframe.get('optimized_pose')
            if pose is None:
                pose = keyframe['pose']
            self.add_points_to_map_with_pose(points_cam, pose)

        self.publish_map_callback()

    def pose_graph_noise(self, translation_sigma, rotation_sigma):
        return gtsam.noiseModel.Diagonal.Sigmas(np.array([
            rotation_sigma,
            rotation_sigma,
            rotation_sigma,
            translation_sigma,
            translation_sigma,
            translation_sigma,
        ], dtype=float))

    def pose_graph_loop_noise(self, edge):
        if not self.pose_graph_loop_adaptive_noise_enabled:
            return self.pose_graph_noise(
                self.pose_graph_loop_translation_sigma,
                self.pose_graph_loop_rotation_sigma,
            )

        inliers = max(1.0, float(edge.get('geometric_inliers', 0) or 0))
        reprojection = edge.get('reprojection_error')
        if reprojection is None or not np.isfinite(reprojection):
            reprojection = self.pose_graph_loop_reference_reprojection_px
        reprojection = max(1.0e-6, float(reprojection))

        inlier_confidence = min(2.0, inliers / self.pose_graph_loop_reference_inliers)
        reprojection_confidence = min(
            2.0,
            self.pose_graph_loop_reference_reprojection_px / reprojection,
        )
        confidence = max(0.25, np.sqrt(inlier_confidence * reprojection_confidence))
        sigma_scale = 1.0 / confidence

        translation_sigma = float(np.clip(
            self.pose_graph_loop_translation_sigma * sigma_scale,
            self.pose_graph_loop_min_sigma,
            self.pose_graph_loop_max_sigma,
        ))
        rotation_sigma = float(np.clip(
            self.pose_graph_loop_rotation_sigma * sigma_scale,
            self.pose_graph_loop_min_sigma,
            self.pose_graph_loop_max_sigma,
        ))
        base_noise = self.pose_graph_noise(translation_sigma, rotation_sigma)
        if self.pose_graph_loop_huber_k > 0.0:
            return gtsam.noiseModel.Robust.Create(
                gtsam.noiseModel.mEstimator.Huber.Create(self.pose_graph_loop_huber_k),
                base_noise,
            )
        return base_noise

    def output_pose(self, advance=False):
        if (
            not self.pose_graph_output_smoothing_enabled
            or self.output_pose_smoothing_remaining <= 0
        ):
            return self.copy_pose(self.current_pose)

        alpha = float(
            self.output_pose_smoothing_remaining
            / self.pose_graph_output_smoothing_frames
        )
        residual_rotation = self.output_pose_residual.rotation().matrix()
        residual_rotvec = R_scipy.from_matrix(residual_rotation).as_rotvec()
        interpolated_rotation = R_scipy.from_rotvec(residual_rotvec * alpha).as_matrix()
        interpolated_translation = np.array([
            float(self.output_pose_residual.x()),
            float(self.output_pose_residual.y()),
            float(self.output_pose_residual.z()),
        ], dtype=np.float64) * alpha
        residual = gtsam.Pose3(
            gtsam.Rot3(interpolated_rotation),
            gtsam.Point3(*interpolated_translation),
        )
        pose = self.current_pose.compose(residual)
        if advance:
            self.output_pose_smoothing_remaining -= 1
            if self.output_pose_smoothing_remaining <= 0:
                self.output_pose_residual = gtsam.Pose3()
        return pose

    def pose_correction_stats(self, original_pose, optimized_pose):
        delta = original_pose.between(optimized_pose)
        translation = float(np.linalg.norm([
            float(delta.x()),
            float(delta.y()),
            float(delta.z()),
        ]))
        rotation_deg = float(np.degrees(R_scipy.from_matrix(delta.rotation().matrix()).magnitude()))
        return translation, rotation_deg

    def add_pose_graph_odometry_edge(self, previous_keyframe, current_keyframe):
        if not self.pose_graph_enabled or previous_keyframe is None:
            return

        measurement = previous_keyframe['pose'].between(current_keyframe['pose'])
        self.pose_graph_edges.append({
            'type': 'odom',
            'from_id': int(previous_keyframe['id']),
            'to_id': int(current_keyframe['id']),
            'measurement': measurement,
        })

    def optimize_pose_graph(self):
        self.last_pose_graph_status = {'status': 'not_run'}
        if not self.pose_graph_enabled or len(self.keyframes) < 2:
            self.last_pose_graph_status = {'status': 'disabled_or_too_few_keyframes'}
            return False

        output_pose_before_optimization = self.output_pose(advance=False)

        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        keyframe_by_id = {int(kf['id']): kf for kf in self.keyframes}

        prior_noise = self.pose_graph_noise(
            self.pose_graph_prior_sigma,
            self.pose_graph_prior_sigma,
        )
        first_keyframe = self.keyframes[0]
        graph.add(gtsam.PriorFactorPose3(X(int(first_keyframe['id'])), first_keyframe['pose'], prior_noise))

        for keyframe in self.keyframes:
            keyframe_id = int(keyframe['id'])
            initial_pose = keyframe.get('optimized_pose')
            if initial_pose is None:
                initial_pose = keyframe['pose']
            values.insert(X(keyframe_id), initial_pose)

        odom_noise = self.pose_graph_noise(
            self.pose_graph_odom_translation_sigma,
            self.pose_graph_odom_rotation_sigma,
        )
        loop_noise = self.pose_graph_noise(
            self.pose_graph_loop_translation_sigma,
            self.pose_graph_loop_rotation_sigma,
        )

        for edge in self.pose_graph_edges:
            if edge['from_id'] not in keyframe_by_id or edge['to_id'] not in keyframe_by_id:
                continue
            noise = self.pose_graph_loop_noise(edge) if edge['type'] == 'loop' else odom_noise
            graph.add(gtsam.BetweenFactorPose3(
                X(edge['from_id']),
                X(edge['to_id']),
                edge['measurement'],
                noise,
            ))

        try:
            params = gtsam.LevenbergMarquardtParams()
            optimizer = gtsam.LevenbergMarquardtOptimizer(graph, values, params)
            result = optimizer.optimize()
        except Exception as exc:
            self.last_pose_graph_status = {
                'status': 'optimizer_failed',
                'detail': str(exc),
            }
            self.get_logger().warn(f'Pose graph optimization failed: {exc}', throttle_duration_sec=5.0)
            return False

        optimized_poses = {}
        max_keyframe_correction = 0.0
        for keyframe in self.keyframes:
            keyframe_id = int(keyframe['id'])
            optimized_pose = result.atPose3(X(keyframe_id))
            optimized_poses[keyframe_id] = optimized_pose
            correction_m, _ = self.pose_correction_stats(keyframe['pose'], optimized_pose)
            max_keyframe_correction = max(max_keyframe_correction, correction_m)

        latest_keyframe = self.keyframes[-1]
        latest_id = int(latest_keyframe['id'])
        latest_correction_m, latest_correction_deg = self.pose_correction_stats(
            latest_keyframe['pose'],
            optimized_poses[latest_id],
        )
        if (
            self.pose_graph_max_latest_correction_m > 0.0
            and latest_correction_m > self.pose_graph_max_latest_correction_m
        ):
            self.last_pose_graph_status = {
                'status': 'rejected_latest_translation',
                'latest_correction_m': latest_correction_m,
                'latest_correction_deg': latest_correction_deg,
                'max_keyframe_correction_m': max_keyframe_correction,
            }
            self.get_logger().warn(
                'Pose graph optimization rejected: latest correction too large '
                f'({latest_correction_m:.2f}m > {self.pose_graph_max_latest_correction_m:.2f}m).',
                throttle_duration_sec=5.0,
            )
            return False
        if (
            self.pose_graph_max_latest_correction_deg > 0.0
            and latest_correction_deg > self.pose_graph_max_latest_correction_deg
        ):
            self.last_pose_graph_status = {
                'status': 'rejected_latest_rotation',
                'latest_correction_m': latest_correction_m,
                'latest_correction_deg': latest_correction_deg,
                'max_keyframe_correction_m': max_keyframe_correction,
            }
            self.get_logger().warn(
                'Pose graph optimization rejected: latest rotation correction too large '
                f'({latest_correction_deg:.1f}deg > {self.pose_graph_max_latest_correction_deg:.1f}deg).',
                throttle_duration_sec=5.0,
            )
            return False
        if (
            self.pose_graph_max_keyframe_correction_m > 0.0
            and max_keyframe_correction > self.pose_graph_max_keyframe_correction_m
        ):
            self.last_pose_graph_status = {
                'status': 'rejected_keyframe_translation',
                'latest_correction_m': latest_correction_m,
                'latest_correction_deg': latest_correction_deg,
                'max_keyframe_correction_m': max_keyframe_correction,
            }
            self.get_logger().warn(
                'Pose graph optimization rejected: keyframe correction too large '
                f'({max_keyframe_correction:.2f}m > {self.pose_graph_max_keyframe_correction_m:.2f}m).',
                throttle_duration_sec=5.0,
            )
            return False

        for keyframe in self.keyframes:
            keyframe_id = int(keyframe['id'])
            keyframe['optimized_pose'] = optimized_poses[keyframe_id]
            keyframe['pose'] = keyframe['optimized_pose']
            keyframe['position'] = self.pose_to_world_position(keyframe['pose'])

        latest_keyframe = self.keyframes[-1]
        self.current_pose = self.copy_pose(latest_keyframe['pose'])
        self.last_keyframe_pose = self.copy_pose(latest_keyframe['pose'])
        should_smooth_output = (
            self.pose_graph_output_smoothing_enabled
            and (
                self.output_pose_smoothing_remaining > 0
                or latest_correction_m
                >= self.pose_graph_output_smoothing_min_translation_m
                or latest_correction_deg
                >= self.pose_graph_output_smoothing_min_rotation_deg
            )
        )
        if should_smooth_output:
            self.output_pose_residual = self.current_pose.between(
                output_pose_before_optimization
            )
            self.output_pose_smoothing_remaining = self.pose_graph_output_smoothing_frames
        else:
            self.output_pose_residual = gtsam.Pose3()
            self.output_pose_smoothing_remaining = 0
        self.rebuild_map_from_keyframes()
        self.publish_loop_markers()
        self.last_pose_graph_status = {
            'status': 'optimized',
            'latest_correction_m': latest_correction_m,
            'latest_correction_deg': latest_correction_deg,
            'max_keyframe_correction_m': max_keyframe_correction,
        }
        return True

    def make_global_descriptor(self, left_data):
        descriptors = left_data.get('descriptors')
        if descriptors is None:
            return None

        desc = descriptors[0].detach().float().cpu().numpy()
        if desc.size == 0:
            return None
        if desc.ndim == 2:
            descriptor_axis = 0 if desc.shape[0] in (128, 256) else 1
            global_desc = np.mean(desc, axis=1 if descriptor_axis == 0 else 0)
        else:
            global_desc = desc.reshape(-1)

        norm = np.linalg.norm(global_desc)
        if norm < 1e-9:
            return None
        return (global_desc / norm).astype(np.float32)

    def refresh_loop_candidate_descriptor_matrix(self):
        descriptors = []
        filtered_candidates = []
        descriptor_shape = None
        for candidate in self.loop_candidate_window:
            descriptor = candidate.get('descriptor')
            if descriptor is None:
                continue
            if descriptor_shape is None:
                descriptor_shape = descriptor.shape
            if descriptor.shape != descriptor_shape:
                continue
            descriptors.append(descriptor)
            filtered_candidates.append(candidate)

        self.loop_candidate_window = filtered_candidates
        if descriptors:
            self.loop_candidate_descriptor_matrix = np.vstack(descriptors).astype(np.float32)
        else:
            self.loop_candidate_descriptor_matrix = None

    def update_loop_candidate_window(self, newest_keyframe_id):
        if not self.loop_sliding_window_enabled:
            return

        changed = False
        while self.loop_window_next_index < len(self.keyframes):
            candidate = self.keyframes[self.loop_window_next_index]
            if newest_keyframe_id - int(candidate['id']) < self.loop_min_keyframe_gap:
                break

            if candidate.get('descriptor') is not None:
                self.loop_candidate_window.append(candidate)
                changed = True

            self.loop_window_next_index += 1

        while len(self.loop_candidate_window) > self.loop_sliding_window_size:
            self.loop_candidate_window.pop(0)
            changed = True

        if changed:
            self.refresh_loop_candidate_descriptor_matrix()

    def detect_loop_closure_candidates(self, keyframe):
        self.last_loop_candidate_status = {
            'status': 'not_run',
            'candidate_count': 0,
            'best_score': '',
            'best_keyframe_id': '',
            'over_threshold': 0,
        }
        if not self.loop_closure_enabled or keyframe['descriptor'] is None:
            self.last_loop_candidate_status['status'] = (
                'disabled' if not self.loop_closure_enabled else 'missing_descriptor'
            )
            return []

        if self.loop_sliding_window_enabled:
            self.update_loop_candidate_window(int(keyframe['id']))
            candidates = self.loop_candidate_window
        else:
            if len(self.keyframes) <= self.loop_min_keyframe_gap:
                self.last_loop_candidate_status['status'] = 'too_few_keyframes'
                return []
            candidates = self.keyframes[:-self.loop_min_keyframe_gap]
            if self.loop_max_candidates > 0:
                candidates = candidates[-self.loop_max_candidates:]

        if not candidates:
            self.last_loop_candidate_status['status'] = 'no_candidates'
            return []

        if (
            self.loop_sliding_window_enabled
            and self.loop_candidate_descriptor_matrix is not None
            and self.loop_candidate_descriptor_matrix.shape[1:] == keyframe['descriptor'].shape
        ):
            scores = self.loop_candidate_descriptor_matrix @ keyframe['descriptor']
            best_index = int(np.argmax(scores))
            best_score = float(scores[best_index])
            over_threshold = int(np.sum(scores >= self.loop_similarity_threshold))
            self.last_loop_candidate_status = {
                'status': 'candidates_scored',
                'candidate_count': int(len(candidates)),
                'best_score': best_score,
                'best_keyframe_id': int(candidates[best_index]['id']),
                'over_threshold': over_threshold,
            }
            ranked_indices = np.argsort(scores)[::-1]
            ranked_loops = []
            for candidate_index in ranked_indices[:self.loop_top_k_candidates]:
                score = float(scores[int(candidate_index)])
                if score < self.loop_similarity_threshold:
                    continue
                candidate = candidates[int(candidate_index)]
                ranked_loops.append({
                    'from_id': int(candidate['id']),
                    'to_id': int(keyframe['id']),
                    'score': score,
                    'candidate': candidate,
                    'from_position': candidate['position'],
                    'to_position': keyframe['position'],
                })
            return ranked_loops
        else:
            scored_candidates = []
            for candidate in candidates:
                descriptor = candidate.get('descriptor')
                if descriptor is None or descriptor.shape != keyframe['descriptor'].shape:
                    continue
                score = float(np.dot(keyframe['descriptor'], descriptor))
                if score >= self.loop_similarity_threshold:
                    scored_candidates.append((score, candidate))

            scored_candidates.sort(key=lambda item: item[0], reverse=True)
            all_scores = []
            for candidate in candidates:
                descriptor = candidate.get('descriptor')
                if descriptor is None or descriptor.shape != keyframe['descriptor'].shape:
                    continue
                all_scores.append((float(np.dot(keyframe['descriptor'], descriptor)), candidate))
            if all_scores:
                best_score, best_candidate = max(all_scores, key=lambda item: item[0])
                self.last_loop_candidate_status = {
                    'status': 'candidates_scored',
                    'candidate_count': int(len(all_scores)),
                    'best_score': float(best_score),
                    'best_keyframe_id': int(best_candidate['id']),
                    'over_threshold': int(len(scored_candidates)),
                }
            else:
                self.last_loop_candidate_status = {
                    'status': 'descriptor_shape_mismatch',
                    'candidate_count': 0,
                    'best_score': '',
                    'best_keyframe_id': '',
                    'over_threshold': 0,
                }
            ranked_loops = []
            for score, candidate in scored_candidates[:self.loop_top_k_candidates]:
                ranked_loops.append({
                    'from_id': int(candidate['id']),
                    'to_id': int(keyframe['id']),
                    'score': float(score),
                    'candidate': candidate,
                    'from_position': candidate['position'],
                    'to_position': keyframe['position'],
                })
            return ranked_loops

    def detect_loop_closure(self, keyframe):
        candidates = self.detect_loop_closure_candidates(keyframe)
        return candidates[0] if candidates else None

    def estimate_loop_relative_pose(self, candidate_keyframe, current_left_data):
        candidate_left = candidate_keyframe.get('left_data')
        if candidate_left is None:
            return None, 0, None

        matches = self.match_deep(candidate_left, current_left_data)
        valid = matches > -1
        if int(np.sum(valid)) < 8:
            return None, 0, None

        candidate_3d = candidate_left['points_3d'][valid]
        current_2d = current_left_data['keypoints'][0].detach().cpu().numpy()[matches[valid]]
        valid_3d = ~np.isnan(candidate_3d[:, 0])
        obj_pts = candidate_3d[valid_3d]
        img_pts = current_2d[valid_3d]
        if len(obj_pts) < 8:
            return None, 0, None

        camera_matrix = np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dist_coeffs = np.zeros(4, dtype=np.float64)
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            camera_matrix,
            dist_coeffs,
            reprojectionError=self.loop_max_reprojection_error,
            iterationsCount=100,
            confidence=0.99,
        )
        if not success or inliers is None:
            return None, 0, None

        inlier_indices = inliers.reshape(-1)
        inlier_count = int(len(inlier_indices))
        reprojection_error = self.compute_reprojection_error(
            obj_pts[inlier_indices],
            img_pts[inlier_indices],
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )
        if inlier_count < self.loop_min_geometric_inliers:
            return None, inlier_count, reprojection_error
        if (
            self.loop_max_reprojection_error > 0.0
            and reprojection_error is not None
            and reprojection_error > self.loop_max_reprojection_error
        ):
            return None, inlier_count, reprojection_error

        R_pnp, _ = cv2.Rodrigues(rvec)
        R_rel = R_pnp.T
        t_rel = (-R_pnp.T @ tvec).flatten()
        relative_pose = gtsam.Pose3(
            gtsam.Rot3(R_rel),
            gtsam.Point3(float(t_rel[0]), float(t_rel[1]), float(t_rel[2])),
        )
        return relative_pose, inlier_count, reprojection_error

    def register_keyframe_for_loop_closure(self, left_data, inlier_count, points_cam):
        previous_keyframe = self.keyframes[-1] if self.keyframes else None
        keyframe = {
            'id': self.keyframe_count,
            'pose': self.copy_pose(self.current_pose),
            'optimized_pose': self.copy_pose(self.current_pose),
            'position': self.pose_to_world_position(self.current_pose),
            'descriptor': self.make_global_descriptor(left_data),
            'left_data': left_data,
            'points_cam': np.asarray(points_cam, dtype=np.float32).copy(),
        }
        if self.loop_closure_enabled and inlier_count >= self.loop_min_visual_inliers:
            loop_candidates = self.detect_loop_closure_candidates(keyframe)
        else:
            loop_candidates = []
            self.last_loop_candidate_status = {
                'status': 'low_visual_inliers' if self.loop_closure_enabled else 'disabled',
                'candidate_count': 0,
                'best_score': '',
                'best_keyframe_id': '',
                'over_threshold': 0,
            }
        self.add_pose_graph_odometry_edge(previous_keyframe, keyframe)
        self.keyframes.append(keyframe)

        rejected_loop_count = 0
        for loop in loop_candidates:
            relative_pose, geometric_inliers, reprojection_error = self.estimate_loop_relative_pose(
                loop['candidate'],
                left_data,
            )
            if relative_pose is None:
                rejected_loop_count += 1
                self.get_logger().warn(
                    f"Loop closure 후보 기각: keyframe {loop['from_id']} -> {loop['to_id']} "
                    f"(score={loop['score']:.3f}, inliers={geometric_inliers}, "
                    f"reproj={reprojection_error})",
                    throttle_duration_sec=2.0,
                )
                continue

            loop['measurement'] = relative_pose
            loop['geometric_inliers'] = geometric_inliers
            loop['reprojection_error'] = reprojection_error
            loop_edge = {
                'type': 'loop',
                'from_id': int(loop['from_id']),
                'to_id': int(loop['to_id']),
                'measurement': relative_pose,
                'score': float(loop['score']),
                'geometric_inliers': int(geometric_inliers),
                'reprojection_error': reprojection_error,
            }
            self.pose_graph_edges.append(loop_edge)
            optimized = False
            if self.pose_graph_optimize_on_loop:
                optimized = self.optimize_pose_graph()
            else:
                self.last_pose_graph_status = {'status': 'optimize_disabled'}
                self.publish_loop_markers()
            loop['pose_graph_optimized'] = optimized
            loop['pose_graph_status'] = dict(self.last_pose_graph_status)
            if optimized or not self.pose_graph_optimize_on_loop:
                self.loop_edges.append(loop)
            else:
                try:
                    self.pose_graph_edges.remove(loop_edge)
                except ValueError:
                    pass
            self.get_logger().warn(
                f"Loop closure 후보 감지: keyframe {loop['from_id']} -> {loop['to_id']} "
                f"(score={loop['score']:.3f}, inliers={geometric_inliers}, "
                f"reproj={reprojection_error:.3f}, optimized={optimized}, "
                f"pgo_status={self.last_pose_graph_status.get('status', '')}, "
                f"rejected_before={rejected_loop_count})"
            )
            if optimized or not self.pose_graph_optimize_on_loop:
                return loop
            rejected_loop_count += 1

        return None

    def publish_loop_markers(self, clear=False):
        marker = Marker()
        marker.header.frame_id = self.world_frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'loop_closures'
        marker.id = 0

        if clear:
            marker.action = Marker.DELETEALL
            self.loop_marker_pub.publish(marker)
            return

        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.scale.x = 0.025
        marker.color.r = 1.0
        marker.color.g = 0.85
        marker.color.b = 0.1
        marker.color.a = 1.0
        marker.pose.orientation.w = 1.0

        for edge in self.loop_edges:
            for position in (edge['from_position'], edge['to_position']):
                point = Point()
                point.x = float(position[0])
                point.y = float(position[1])
                point.z = float(position[2])
                marker.points.append(point)

        self.loop_marker_pub.publish(marker)

    def update_calibration_diagnostics(self, epipolar_error, valid_depth_points, depth_median, stereo_matches):
        if not self.calibration_diag_enabled:
            self.latest_calibration_status = 'DISABLED'
            self.latest_calibration_warnings = ''
            return

        warnings = []
        if stereo_matches <= 0 or epipolar_error is None:
            warnings.append('no_stereo_matches')
        elif self.calib_epipolar_warn_px > 0.0 and epipolar_error > self.calib_epipolar_warn_px:
            warnings.append(f'epipolar_error>{self.calib_epipolar_warn_px:.2f}px')

        if valid_depth_points < self.calib_min_valid_depth_points:
            warnings.append(f'valid_depth_points<{self.calib_min_valid_depth_points}')

        if depth_median is not None:
            if depth_median < self.calib_depth_min_m:
                warnings.append(f'depth_median<{self.calib_depth_min_m:.2f}m')
            if self.calib_depth_max_m > 0.0 and depth_median > self.calib_depth_max_m:
                warnings.append(f'depth_median>{self.calib_depth_max_m:.2f}m')

        status = 'OK' if not warnings else 'WARN'
        warning_text = ';'.join(warnings)
        self.latest_calibration_status = status
        self.latest_calibration_warnings = warning_text

        now = time.monotonic()
        if now - self.last_calibration_diag_time < self.calib_log_period_sec:
            return
        self.last_calibration_diag_time = now

        epipolar_text = 'nan' if epipolar_error is None else f'{epipolar_error:.3f}'
        depth_text = 'nan' if depth_median is None else f'{depth_median:.3f}'
        diag_msg = String()
        diag_msg.data = (
            f'status={status}, '
            f'epipolar_median_px={epipolar_text}, '
            f'stereo_matches={stereo_matches}, '
            f'valid_depth_points={valid_depth_points}, '
            f'depth_median_m={depth_text}, '
            f'warnings={warning_text}'
        )
        self.calibration_diag_pub.publish(diag_msg)

        if warnings:
            self.get_logger().warn(f'Calibration diagnostic: {diag_msg.data}')
        else:
            self.get_logger().info(f'Calibration diagnostic: {diag_msg.data}', throttle_duration_sec=5.0)

    def publish_match_image(self, left_cv, right_cv, pred_left, pred_right, matches_stereo, header):
        """Publish the current stereo debug image independently from VIO success."""
        if not self.publish_match_visualization:
            return
        if self.match_pub.get_subscription_count() == 0:
            return

        valid = matches_stereo > -1
        mkpts0 = pred_left['keypoints'][0].cpu().numpy()[valid]
        mkpts1 = pred_right['keypoints'][0].cpu().numpy()[matches_stereo[valid]]

        out_img = np.hstack((left_cv, right_cv))
        out_img = cv2.cvtColor(out_img, cv2.COLOR_GRAY2BGR)

        width = left_cv.shape[1]
        for pt0, pt1 in zip(mkpts0, mkpts1):
            x0, y0 = int(pt0[0]), int(pt0[1])
            x1, y1 = int(pt1[0]) + width, int(pt1[1])
            cv2.circle(out_img, (x0, y0), 2, (0, 255, 0), -1)
            cv2.circle(out_img, (x1, y1), 2, (0, 255, 0), -1)

        match_msg = self.bridge.cv2_to_imgmsg(out_img, encoding='bgr8')
        match_msg.header = header
        self.match_pub.publish(match_msg)

    def ensure_superglue(self):
        if self.superglue is not None:
            return
        self.superglue = SuperGlue(self.superglue_config).to(self.device).eval()

    def publish_external_vins_features(
        self,
        current_left,
        current_right,
        stereo_matches,
        header,
        timestamp_ns,
    ):
        """Publish persistent deep tracks in the VINS PointCloud feature format."""
        if self.vins_feature_pub is None:
            return {'published': False, 'stereo_count': 0, 'reason': 'publisher_disabled'}

        left_keypoints = current_left['keypoints'][0].detach().cpu().numpy()
        right_keypoints = current_right['keypoints'][0].detach().cpu().numpy()
        feature_count = len(left_keypoints)
        current_ids = np.full(feature_count, -1, dtype=np.int64)
        current_ages = np.zeros(feature_count, dtype=np.int32)
        velocities = np.zeros((feature_count, 2), dtype=np.float64)
        right_velocities = np.zeros((feature_count, 2), dtype=np.float64)
        previous_index_for_current = np.full(feature_count, -1, dtype=np.int32)
        dt = 1.0e-6

        if (
            self.prev_left_data is not None
            and self.vins_previous_feature_ids is not None
        ):
            previous_keypoints = (
                self.prev_left_data['keypoints'][0].detach().cpu().numpy()
            )
            temporal_matches = self.match_deep(self.prev_left_data, current_left)
            dt = max(
                1.0e-6,
                (timestamp_ns - self.last_image_time) * 1.0e-9
                if self.last_image_time is not None else 0.0,
            )
            candidates = [
                (previous_index, int(current_index))
                for previous_index, current_index in enumerate(temporal_matches)
                if (
                    0 <= current_index < feature_count
                    and previous_index < len(self.vins_previous_feature_ids)
                    and int(self.vins_previous_feature_ids[previous_index]) >= 0
                )
            ]
            accepted = np.ones(len(candidates), dtype=bool)
            if self.vins_external_feature_ransac_px > 0.0 and len(candidates) >= 8:
                previous_points = np.asarray(
                    [previous_keypoints[previous_index] for previous_index, _ in candidates],
                    dtype=np.float32,
                )
                current_points = np.asarray(
                    [left_keypoints[current_index] for _, current_index in candidates],
                    dtype=np.float32,
                )
                _, ransac_mask = cv2.findFundamentalMat(
                    previous_points,
                    current_points,
                    cv2.FM_RANSAC,
                    self.vins_external_feature_ransac_px,
                    0.999,
                )
                accepted = (
                    ransac_mask.reshape(-1).astype(bool)
                    if ransac_mask is not None and len(ransac_mask) == len(candidates)
                    else np.zeros(len(candidates), dtype=bool)
                )

            for (previous_index, current_index), is_inlier in zip(candidates, accepted):
                if not is_inlier:
                    continue
                if current_index < 0 or current_index >= feature_count:
                    continue
                if previous_index >= len(self.vins_previous_feature_ids):
                    continue
                displacement_px = float(np.linalg.norm(
                    left_keypoints[current_index] - previous_keypoints[previous_index]
                ))
                if (
                    self.vins_external_feature_max_track_displacement_px > 0.0
                    and displacement_px > self.vins_external_feature_max_track_displacement_px
                ):
                    continue
                feature_id = int(self.vins_previous_feature_ids[previous_index])
                if feature_id < 0 or current_ids[current_index] >= 0:
                    continue
                previous_age = (
                    int(self.vins_previous_feature_ages[previous_index])
                    if (
                        self.vins_previous_feature_ages is not None
                        and previous_index < len(self.vins_previous_feature_ages)
                    ) else 0
                )
                previous_normalized = np.array([
                    (previous_keypoints[previous_index, 0] - self.cx) / self.fx,
                    (previous_keypoints[previous_index, 1] - self.cy) / self.fy,
                ])
                current_normalized = np.array([
                    (left_keypoints[current_index, 0] - self.cx) / self.fx,
                    (left_keypoints[current_index, 1] - self.cy) / self.fy,
                ])
                velocities[current_index] = (
                    current_normalized - previous_normalized
                ) / dt
                if (
                    self.vins_external_feature_max_velocity > 0.0
                    and np.linalg.norm(velocities[current_index])
                    > self.vins_external_feature_max_velocity
                ):
                    velocities[current_index] = 0.0
                    continue
                current_ids[current_index] = feature_id
                current_ages[current_index] = previous_age + 1
                previous_index_for_current[current_index] = int(previous_index)

        tracked_mask = current_ids >= 0
        new_indices = np.flatnonzero(~tracked_mask)
        if len(new_indices):
            current_ids[new_indices] = np.arange(
                self.vins_next_feature_id,
                self.vins_next_feature_id + len(new_indices),
                dtype=np.int64,
            )
            self.vins_next_feature_id += len(new_indices)
            current_ages[new_indices] = 1

        valid_right_indices = np.full(feature_count, -1, dtype=np.int32)
        stereo_valid = np.zeros(feature_count, dtype=bool)
        for left_index in range(feature_count):
            right_index = int(stereo_matches[left_index])
            if right_index < 0 or right_index >= len(right_keypoints):
                continue
            right_keypoint = right_keypoints[right_index]
            if (
                self.max_epipolar_error > 0.0
                and abs(left_keypoints[left_index, 1] - right_keypoint[1])
                > self.max_epipolar_error
            ):
                continue
            disparity = float(left_keypoints[left_index, 0] - right_keypoint[0])
            if disparity <= self.min_disparity:
                continue
            depth = self.fx * self.baseline / disparity
            if not np.isfinite(depth) or depth < self.triangulation_min_depth_m:
                continue
            if self.triangulation_max_depth_m > 0.0 and depth > self.triangulation_max_depth_m:
                continue
            valid_right_indices[left_index] = right_index
            stereo_valid[left_index] = True

        if self.vins_previous_right_keypoints is not None:
            for left_index in np.flatnonzero(stereo_valid & (previous_index_for_current >= 0)):
                previous_index = int(previous_index_for_current[left_index])
                if previous_index >= len(self.vins_previous_right_keypoints):
                    continue
                previous_right = self.vins_previous_right_keypoints[previous_index]
                if not np.all(np.isfinite(previous_right)):
                    continue
                right_index = int(valid_right_indices[left_index])
                current_right = right_keypoints[right_index]
                previous_normalized = np.array([
                    (previous_right[0] - self.cx) / self.fx,
                    (previous_right[1] - self.cy) / self.fy,
                ])
                current_normalized = np.array([
                    (current_right[0] - self.cx) / self.fx,
                    (current_right[1] - self.cy) / self.fy,
                ])
                right_velocity = (current_normalized - previous_normalized) / dt
                if (
                    self.vins_external_feature_max_velocity > 0.0
                    and np.linalg.norm(right_velocity)
                    > self.vins_external_feature_max_velocity
                ):
                    continue
                right_velocities[left_index] = right_velocity

        stereo_count = int(np.count_nonzero(stereo_valid))
        if stereo_count < self.vins_external_feature_min_stereo_count:
            return {
                'published': False,
                'stereo_count': stereo_count,
                'reason': 'insufficient_stereo_features',
            }

        selected = np.arange(feature_count)
        if 0 < self.vins_external_feature_max_count < feature_count:
            scores = current_left['scores'][0].detach().cpu().numpy()
            stereo_rank = (
                stereo_valid.astype(np.int32)
                if self.vins_external_feature_stereo_priority
                else np.zeros(feature_count, dtype=np.int32)
            )
            ranked = np.lexsort((-scores, -current_ages, -stereo_rank))

            grid_rows = self.vins_external_feature_grid_rows
            grid_cols = self.vins_external_feature_grid_cols
            if grid_rows * grid_cols > 1:
                grid_width = max(
                    1.0,
                    float(self.processing_width),
                    float(np.max(left_keypoints[:, 0]) + 1.0),
                )
                grid_height = max(
                    1.0,
                    float(self.processing_height),
                    float(np.max(left_keypoints[:, 1]) + 1.0),
                )
                cell_quota = int(np.ceil(
                    self.vins_external_feature_max_count / (grid_rows * grid_cols)
                ))
                cell_counts = np.zeros((grid_rows, grid_cols), dtype=np.int32)
                distributed = []
                deferred = []
                for index in ranked:
                    row = min(
                        grid_rows - 1,
                        max(0, int(left_keypoints[index, 1] * grid_rows / grid_height)),
                    )
                    col = min(
                        grid_cols - 1,
                        max(0, int(left_keypoints[index, 0] * grid_cols / grid_width)),
                    )
                    if cell_counts[row, col] < cell_quota:
                        distributed.append(int(index))
                        cell_counts[row, col] += 1
                    else:
                        deferred.append(int(index))
                selected = np.asarray(
                    (distributed + deferred)[:self.vins_external_feature_max_count],
                    dtype=np.int32,
                )
            else:
                selected = ranked[:self.vins_external_feature_max_count]

        if self.vins_external_feature_require_stereo:
            selected = selected[stereo_valid[selected]]
        if len(selected) == 0:
            return {
                'published': False,
                'stereo_count': stereo_count,
                'reason': 'no_selected_stereo_features',
            }
        tracked_selected = selected[current_ages[selected] > 1]
        new_selected = selected[current_ages[selected] <= 1]
        has_persistent_tracks = len(tracked_selected) > 0
        if has_persistent_tracks and self.vins_external_feature_min_tracked_ratio > 0.0:
            tracked_ratio = len(tracked_selected) / max(1, len(selected))
            if tracked_ratio < self.vins_external_feature_min_tracked_ratio:
                self.vins_previous_feature_ids = None
                self.vins_previous_feature_ages = None
                self.vins_previous_right_keypoints = None
                return {
                    'published': False,
                    'stereo_count': stereo_count,
                    'reason': 'insufficient_tracked_feature_ratio',
                }
        if (
            has_persistent_tracks
            and self.vins_external_feature_max_new_ratio < 1.0
            and len(new_selected)
        ):
            max_new = int(np.floor(
                len(selected) * self.vins_external_feature_max_new_ratio
            ))
            selected = np.concatenate((tracked_selected, new_selected[:max_new]))
            if len(selected) == 0:
                self.vins_previous_feature_ids = None
                self.vins_previous_feature_ages = None
                self.vins_previous_right_keypoints = None
                return {
                    'published': False,
                    'stereo_count': stereo_count,
                    'reason': 'new_feature_ratio_gate',
                }

        message = PointCloud()
        message.header = header
        channel_names = (
            'feature_id', 'camera_id', 'u', 'v', 'velocity_x', 'velocity_y'
        )
        message.channels = [ChannelFloat32(name=name) for name in channel_names]

        def append_observation(feature_id, camera_id, keypoint, velocity):
            normalized_x = (float(keypoint[0]) - self.cx) / self.fx
            normalized_y = (float(keypoint[1]) - self.cy) / self.fy
            message.points.append(Point32(
                x=float(normalized_x), y=float(normalized_y), z=1.0
            ))
            values = (
                float(feature_id), float(camera_id),
                float(keypoint[0]), float(keypoint[1]),
                float(velocity[0]), float(velocity[1]),
            )
            for channel, value in zip(message.channels, values):
                channel.values.append(value)

        for left_index in selected:
            feature_id = int(current_ids[left_index])
            velocity = velocities[left_index]
            append_observation(feature_id, 0, left_keypoints[left_index], velocity)

            right_index = int(valid_right_indices[left_index])
            if right_index < 0:
                continue
            right_keypoint = right_keypoints[right_index]
            append_observation(feature_id, 1, right_keypoint, right_velocities[left_index])

        self.vins_feature_pub.publish(message)
        published_ids = np.full(feature_count, -1, dtype=np.int64)
        published_ages = np.zeros(feature_count, dtype=np.int32)
        published_right_keypoints = np.full((feature_count, 2), np.nan, dtype=np.float64)
        published_ids[selected] = current_ids[selected]
        published_ages[selected] = current_ages[selected]
        for left_index in selected:
            right_index = int(valid_right_indices[left_index])
            if right_index >= 0:
                published_right_keypoints[left_index] = right_keypoints[right_index]
        self.vins_previous_feature_ids = published_ids
        self.vins_previous_feature_ages = published_ages
        self.vins_previous_right_keypoints = published_right_keypoints
        return {'published': True, 'stereo_count': stereo_count, 'reason': ''}

    def match_deep(self, left_data, right_data):
        n0 = int(left_data['keypoints'].shape[1])
        n1 = int(right_data['keypoints'].shape[1])
        if n0 == 0 or n1 == 0:
            return np.full(n0, -1, dtype=np.int32)

        if self.deep_matcher_name == 'lightglue' and self.lightglue is not None:
            try:
                return self.match_lightglue(left_data, right_data)
            except Exception as exc:
                self.get_logger().warn(
                    f'LightGlue match failed, falling back to SuperGlue: {exc}',
                    throttle_duration_sec=5.0,
                )

        self.ensure_superglue()
        return self.match_superglue(left_data, right_data)

    def match_superglue(self, left_data, right_data):
        data = {
            'image0': left_data['image'],
            'image1': right_data['image'],
            'keypoints0': left_data['keypoints'],
            'keypoints1': right_data['keypoints'],
            'descriptors0': left_data['descriptors'],
            'descriptors1': right_data['descriptors'],
            'scores0': left_data['scores'],
            'scores1': right_data['scores'],
        }
        with torch.no_grad():
            pred = self.superglue(data)
        return pred['matches0'][0].detach().cpu().numpy().astype(np.int32)

    def lightglue_features(self, features):
        descriptors = features['descriptors'][0]
        if descriptors.ndim == 2 and descriptors.shape[0] in (128, 256):
            descriptors = descriptors.transpose(0, 1)
        _, _, height, width = features['image'].shape
        return {
            'keypoints': features['keypoints'],
            'descriptors': descriptors.unsqueeze(0),
            'scores': features['scores'],
            'image_size': torch.tensor(
                [[width, height]],
                dtype=torch.float32,
                device=self.device,
            ),
        }

    def match_lightglue(self, left_data, right_data):
        data = {
            'image0': self.lightglue_features(left_data),
            'image1': self.lightglue_features(right_data),
        }
        with torch.no_grad():
            pred = self.lightglue(data)

        n0 = int(left_data['keypoints'].shape[1])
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

    def publish_trajectory(self, odom_msg=None, clear=False, stamp=None):
        if clear:
            self.trajectory_msg = Path()
            self.trajectory_msg.header.frame_id = self.world_frame_id
            self.trajectory_msg.header.stamp = stamp or self.get_clock().now().to_msg()
            self.trajectory_pub.publish(self.trajectory_msg)
            return

        if odom_msg is None:
            return

        pose_msg = PoseStamped()
        pose_msg.header = odom_msg.header
        pose_msg.pose = odom_msg.pose.pose

        self.trajectory_msg.header = odom_msg.header
        self.trajectory_msg.poses.append(pose_msg)
        if self.trajectory_max_length > 0 and len(self.trajectory_msg.poses) > self.trajectory_max_length:
            self.trajectory_msg.poses = self.trajectory_msg.poses[-self.trajectory_max_length:]

        self.trajectory_pub.publish(self.trajectory_msg)

    def publish_odometry_and_tf(self, stamp, angular_velocity=None, pose=None):
        odom_msg = Odometry()
        odom_msg.header.stamp = stamp
        odom_msg.header.frame_id = self.world_frame_id

        pose = pose if pose is not None else self.current_pose
        R_mat = pose.rotation().matrix()
        if np.isnan(R_mat).any() or np.isinf(R_mat).any():
            self.get_logger().error('GTSAM/VO pose contains NaN or Inf rotation')
            return None

        t_vec = np.array([
            float(pose.x()),
            float(pose.y()),
            float(pose.z()),
        ])
        if np.isnan(t_vec).any() or np.isinf(t_vec).any():
            self.get_logger().error('GTSAM/VO pose contains NaN or Inf translation')
            return None

        velocity_vec = np.array(self.current_velocity, dtype=float)
        if self.publish_base_link_odometry:
            R_pub = self.body_from_optical @ R_mat @ self.body_from_optical.T
            t_pub = self.body_from_optical @ t_vec
            v_pub = self.body_from_optical @ velocity_vec
            odom_msg.child_frame_id = self.base_frame_id
        else:
            R_pub = R_mat
            t_pub = t_vec
            v_pub = velocity_vec
            odom_msg.child_frame_id = self.camera_frame_id

        q = R_scipy.from_matrix(R_pub).as_quat()
        odom_msg.pose.pose.position.x = float(t_pub[0])
        odom_msg.pose.pose.position.y = float(t_pub[1])
        odom_msg.pose.pose.position.z = float(t_pub[2])
        odom_msg.pose.pose.orientation.x = float(q[0])
        odom_msg.pose.pose.orientation.y = float(q[1])
        odom_msg.pose.pose.orientation.z = float(q[2])
        odom_msg.pose.pose.orientation.w = float(q[3])
        odom_msg.twist.twist.linear.x = float(v_pub[0])
        odom_msg.twist.twist.linear.y = float(v_pub[1])
        odom_msg.twist.twist.linear.z = float(v_pub[2])

        if angular_velocity is not None:
            angular_vec = np.array(angular_velocity, dtype=float)
            if self.publish_base_link_odometry:
                angular_vec = self.body_from_optical @ angular_vec
            odom_msg.twist.twist.angular.x = float(angular_vec[0])
            odom_msg.twist.twist.angular.y = float(angular_vec[1])
            odom_msg.twist.twist.angular.z = float(angular_vec[2])

        self.odom_pub.publish(odom_msg)

        t = TransformStamped()
        t.header.stamp = odom_msg.header.stamp
        t.header.frame_id = self.world_frame_id
        t.child_frame_id = odom_msg.child_frame_id
        t.transform.translation.x = odom_msg.pose.pose.position.x
        t.transform.translation.y = odom_msg.pose.pose.position.y
        t.transform.translation.z = odom_msg.pose.pose.position.z
        t.transform.rotation = odom_msg.pose.pose.orientation
        self.tf_broadcaster.sendTransform(t)

        if self.publish_base_link_odometry:
            camera_tf = TransformStamped()
            camera_tf.header.stamp = odom_msg.header.stamp
            camera_tf.header.frame_id = self.base_frame_id
            camera_tf.child_frame_id = self.camera_frame_id
            camera_tf.transform.translation.x = 0.0
            camera_tf.transform.translation.y = 0.0
            camera_tf.transform.translation.z = 0.0
            camera_q = R_scipy.from_matrix(self.body_from_optical).as_quat()
            camera_tf.transform.rotation.x = float(camera_q[0])
            camera_tf.transform.rotation.y = float(camera_q[1])
            camera_tf.transform.rotation.z = float(camera_q[2])
            camera_tf.transform.rotation.w = float(camera_q[3])
            self.tf_broadcaster.sendTransform(camera_tf)

        self.publish_trajectory(odom_msg)
        return odom_msg

    def stereo_callback(self, left_msg, right_msg):
        try:
            callback_start = time.perf_counter()
            # 1. 소프트웨어 시간 보정 적용
            raw_camera_time = rclpy.time.Time.from_msg(left_msg.header.stamp).nanoseconds
            metrics_row = self._base_metrics_row(raw_camera_time)
            self.received_stereo_frames += 1

            if self.frame_stride > 1 and (self.received_stereo_frames - 1) % self.frame_stride != 0:
                metrics_row['dropped_reason'] = 'frame_stride'
                metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
                self._write_metrics_row(metrics_row)
                return

            if self.max_frame_age_sec > 0.0 and raw_camera_time > 0:
                frame_age_sec = (self.get_clock().now().nanoseconds - raw_camera_time) * 1e-9
                if frame_age_sec > self.max_frame_age_sec:
                    self.get_logger().warn(
                        f'오래된 프레임 드롭: age={frame_age_sec:.3f}s',
                        throttle_duration_sec=1.0
                    )
                    metrics_row['dropped_reason'] = 'frame_age'
                    metrics_row['frame_age_sec'] = frame_age_sec
                    metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
                    self._write_metrics_row(metrics_row)
                    return

            # offset(초)을 나노초로 변환하여 카메라 시간에 더해 IMU 시간축에 맞춤
            corrected_camera_time = raw_camera_time + int(self.cam_imu_time_offset * 1e9)
            metrics_row['corrected_stamp_ns'] = corrected_camera_time

            # 2. 이미지 텐서 변환
            left_cv = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding='mono8')
            right_cv = self.bridge.imgmsg_to_cv2(right_msg, desired_encoding='mono8')

            if self.processing_width > 0 and self.processing_height > 0:
                target_size = (self.processing_width, self.processing_height)
                if left_cv.shape[1::-1] != target_size:
                    left_cv = cv2.resize(left_cv, target_size, interpolation=cv2.INTER_AREA)
                if right_cv.shape[1::-1] != target_size:
                    right_cv = cv2.resize(right_cv, target_size, interpolation=cv2.INTER_AREA)

            if self.clahe is not None:
                left_cv = self.clahe.apply(left_cv)
                right_cv = self.clahe.apply(right_cv)

            # 최적화 1: uint8 상태로 GPU에 업로드 후 병렬 연산으로 타입 변환 및 정규화 (대역폭 절약)
            left_tensor = torch.from_numpy(left_cv).unsqueeze(0).unsqueeze(0).to(self.device, non_blocking=True).float() / 255.0
            right_tensor = torch.from_numpy(right_cv).unsqueeze(0).unsqueeze(0).to(self.device, non_blocking=True).float() / 255.0

            # 최적화 2: GPU에서는 AMP를 쓰고, CPU에서는 bfloat16 mismatch를 피하기 위해 비활성화합니다.
            autocast_context = (
                torch.autocast(device_type=self.device.type)
                if self.device.type == 'cuda'
                else nullcontext()
            )
            with torch.no_grad(), autocast_context:
                # 3. SuperPoint 특징점 추출. 좌/우 이미지를 한 배치로 묶어 GPU 호출 오버헤드를 줄입니다.
                pred_stereo_batch = self.superpoint({'image': torch.cat((left_tensor, right_tensor), dim=0)})
                pred_left = {
                    'keypoints': [pred_stereo_batch['keypoints'][0]],
                    'descriptors': [pred_stereo_batch['descriptors'][0]],
                    'scores': [pred_stereo_batch['scores'][0]],
                }
                pred_right = {
                    'keypoints': [pred_stereo_batch['keypoints'][1]],
                    'descriptors': [pred_stereo_batch['descriptors'][1]],
                    'scores': [pred_stereo_batch['scores'][1]],
                }

                # 추출된 데이터를 깔끔하게 딕셔너리로 포장
                curr_left_data = {
                    'image': left_tensor,
                    'keypoints': torch.stack(pred_left['keypoints']),
                    'descriptors': torch.stack(pred_left['descriptors']),
                    'scores': torch.stack(pred_left['scores'])
                }
                
                curr_right_data = {
                    'image': right_tensor,
                    'keypoints': torch.stack(pred_right['keypoints']),
                    'descriptors': torch.stack(pred_right['descriptors']),
                    'scores': torch.stack(pred_right['scores'])
                }
                metrics_row['processed'] = 1
                metrics_row['keypoints_left'] = int(curr_left_data['keypoints'].shape[1])
                metrics_row['keypoints_right'] = int(curr_right_data['keypoints'].shape[1])

                # 4. [공간 매칭] 현재 왼쪽 ↔ 현재 오른쪽 (장애물의 3D 거리 계산용)
                matches_stereo = self.match_deep(curr_left_data, curr_right_data)
                stereo_match_count = np.sum(matches_stereo > -1)
                metrics_row['stereo_matches'] = int(stereo_match_count)
                self.publish_match_image(left_cv, right_cv, pred_left, pred_right, matches_stereo, left_msg.header)

                # --- 4-1. 스테레오 매칭을 이용한 3D 좌표(Triangulation) 계산 ---
                curr_3d_points = np.full((len(matches_stereo), 3), np.nan) # 매칭 안된 점은 NaN 처리
                stereo_epipolar_error = None
                valid_depth_count = 0
                depth_median = None
                if stereo_match_count > 0:
                    valid_stereo = matches_stereo > -1
                    kpts0_stereo = curr_left_data['keypoints'][0].cpu().numpy()
                    left_matched = kpts0_stereo[valid_stereo]
                    kpts1_stereo = curr_right_data['keypoints'][0].cpu().numpy()[matches_stereo[valid_stereo]]

                    vertical_errors = np.abs(left_matched[:, 1] - kpts1_stereo[:, 1])
                    if vertical_errors.size > 0:
                        stereo_epipolar_error = float(np.median(vertical_errors))
                        metrics_row['stereo_epipolar_error_px'] = stereo_epipolar_error
                    
                    # 시차(Disparity) 계산: x0 - x1 (정렬된 스테레오 이미지라 가정)
                    disparities = left_matched[:, 0] - kpts1_stereo[:, 0]
                    
                    # 노이즈로 인한 음수/0 시차 및 신뢰도 낮은 원거리 포인트(작은 시차) 제거
                    valid_epi = np.ones_like(disparities, dtype=bool)
                    if self.max_epipolar_error > 0.0:
                        valid_epi = vertical_errors <= self.max_epipolar_error
                    valid_disp = (disparities > self.min_disparity) & valid_epi
                    
                    valid_indices = np.where(valid_stereo)[0][valid_disp]
                    left_valid = left_matched[valid_disp]
                    valid_disparities = disparities[valid_disp]

                    # Z = f * B / d, X = (x - cx) * Z / f, Y = (y - cy) * Z / f.
                    # Very small disparities produce far, noisy points that can
                    # destabilize PnP yaw on curves, so keep only a configured
                    # metric depth range.
                    Z_3d = self.fx * self.baseline / valid_disparities
                    depth_valid = np.isfinite(Z_3d) & (Z_3d >= self.triangulation_min_depth_m)
                    if self.triangulation_max_depth_m > 0.0:
                        depth_valid &= Z_3d <= self.triangulation_max_depth_m
                    Z_3d = Z_3d[depth_valid]
                    left_valid = left_valid[depth_valid]
                    valid_indices = valid_indices[depth_valid]

                    X_3d = (left_valid[:, 0] - self.cx) * Z_3d / self.fx
                    Y_3d = (left_valid[:, 1] - self.cy) * Z_3d / self.fy
                    valid_depth_count = int(Z_3d.size)
                    metrics_row['valid_depth_points'] = valid_depth_count
                    if Z_3d.size > 0:
                        depth_median = float(np.median(Z_3d))
                        metrics_row['depth_median_m'] = depth_median

                    if Z_3d.size > 0:
                        curr_3d_points[valid_indices] = np.column_stack((X_3d, Y_3d, Z_3d))
                
                curr_left_data['points_3d'] = curr_3d_points
                self.update_calibration_diagnostics(
                    stereo_epipolar_error,
                    valid_depth_count,
                    depth_median,
                    int(stereo_match_count)
                )
                metrics_row['calibration_status'] = self.latest_calibration_status
                metrics_row['calibration_warnings'] = self.latest_calibration_warnings

                external_feature_status = self.publish_external_vins_features(
                    curr_left_data,
                    curr_right_data,
                    matches_stereo,
                    left_msg.header,
                    corrected_camera_time,
                )
                metrics_row['vins_external_features_published'] = int(
                    external_feature_status['published']
                )
                metrics_row['vins_external_stereo_features'] = int(
                    external_feature_status['stereo_count']
                )
                metrics_row['vins_external_rejected_reason'] = (
                    external_feature_status['reason']
                )

                if (
                    self.publish_vins_external_features
                    and self.vins_external_feature_frontend_only
                ):
                    if external_feature_status['published']:
                        self.last_image_time = corrected_camera_time
                        self.prev_left_data = curr_left_data
                    self.frame_index += 1
                    metrics_row['processing_time_ms'] = (
                        time.perf_counter() - callback_start
                    ) * 1000.0
                    self._write_metrics_row(metrics_row)
                    return

                # 5. [시간/키프레임 매칭] 최근 reference ↔ 현재 왼쪽
                temporal_match_count = 0
                vision_rel_pose = None
                vision_abs_pose = None
                inlier_count = 0
                pnp_reprojection_error = None

                K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])
                dist_coeffs = np.zeros(4)
                tracking_candidate = self.select_tracking_reference(curr_left_data, K, dist_coeffs)
                if tracking_candidate is not None:
                    temporal_match_count = int(tracking_candidate['matches'])
                    inlier_count = int(tracking_candidate['inliers'])
                    pnp_reprojection_error = tracking_candidate['reprojection_error']
                    metrics_row['temporal_matches'] = temporal_match_count
                    metrics_row['pnp_inliers'] = inlier_count
                    metrics_row['pnp_reprojection_error_px'] = pnp_reprojection_error
                    rotation_stats = tracking_candidate.get('rotation_stats', {})
                    metrics_row['essential_inliers'] = int(
                        rotation_stats.get('essential_inliers', 0)
                    )
                    metrics_row['essential_inlier_ratio'] = rotation_stats.get(
                        'essential_inlier_ratio',
                        '',
                    )
                    metrics_row['essential_rotation_deg'] = rotation_stats.get(
                        'essential_rotation_deg',
                        '',
                    )
                    metrics_row['pnp_rotation_deg'] = rotation_stats.get(
                        'pnp_rotation_deg',
                        '',
                    )
                    metrics_row['rotation_disagreement_deg'] = rotation_stats.get(
                        'rotation_disagreement_deg',
                        '',
                    )
                    metrics_row['rotation_source'] = rotation_stats.get(
                        'rotation_source',
                        '',
                    )
                    metrics_row['tracking_reference'] = tracking_candidate.get('source', '')
                    metrics_row['tracking_rejected_references'] = tracking_candidate.get(
                        'rejected_references',
                        '',
                    )
                    if tracking_candidate.get('motion_ba_applied'):
                        metrics_row['motion_ba_applied'] = 1
                        metrics_row['motion_ba_reprojection_error_px'] = tracking_candidate.get(
                            'motion_ba_reprojection_error'
                        )
                    vision_rel_pose = {
                        'R': tracking_candidate['R'],
                        't': tracking_candidate['t'],
                    }
                    vision_rel_pose = self.apply_straight_motion_filter(vision_rel_pose)
                    vision_abs_pose = tracking_candidate.get('absolute_pose')

                # 터미널에 두 가지 매칭 결과를 한눈에 출력
                self.get_logger().info(
                    f'[프레임 {self.frame_index}] 매칭 완료 -> '
                    f'시간(이동 궤적): {temporal_match_count}개 | '
                    f'공간(장애물 깊이): {stereo_match_count}개',
                    throttle_duration_sec=1.0,
                )

            if self.last_image_time is not None and not self.vins_imu_enabled:
                tracking_lost = vision_rel_pose is None or inlier_count < self.min_inliers_for_update
                metrics_row['imu_samples'] = 0
                motion_rejected = False
                motion_reason = ''
                motion_translation = 0.0
                motion_rotation_deg = 0.0
                motion_velocity = 0.0

                if not tracking_lost:
                    initial_vision_pose = self.relative_pose_to_gtsam(vision_rel_pose)
                    initial_abs_pose = (
                        self.copy_pose(vision_abs_pose)
                        if vision_abs_pose is not None
                        else self.current_pose.compose(initial_vision_pose)
                    )
                    (
                        sw_ba_applied,
                        sw_ba_pose,
                        sw_ba_stats,
                    ) = self.refine_sliding_window_ba(curr_left_data, initial_abs_pose)
                    metrics_row['sliding_window_ba_mode'] = sw_ba_stats.get('mode', '')
                    metrics_row['sliding_window_ba_poses'] = int(sw_ba_stats.get('poses', 0))
                    metrics_row['sliding_window_ba_landmarks'] = int(sw_ba_stats.get('landmarks', 0))
                    metrics_row['sliding_window_ba_observations'] = int(
                        sw_ba_stats.get('observations', 0)
                    )
                    if 'initial_error' in sw_ba_stats:
                        metrics_row['sliding_window_ba_initial_error_px'] = (
                            sw_ba_stats['initial_error']
                        )
                    if 'reprojection_error' in sw_ba_stats:
                        metrics_row['sliding_window_ba_reprojection_error_px'] = (
                            sw_ba_stats['reprojection_error']
                        )
                    if 'correction_m' in sw_ba_stats:
                        metrics_row['sliding_window_ba_correction_m'] = sw_ba_stats['correction_m']
                    if 'correction_deg' in sw_ba_stats:
                        metrics_row['sliding_window_ba_correction_deg'] = sw_ba_stats['correction_deg']
                    if sw_ba_applied:
                        metrics_row['sliding_window_ba_applied'] = 1
                        vision_abs_pose = sw_ba_pose
                        refined_relative = self.current_pose.between(sw_ba_pose)
                        vision_rel_pose = {
                            'R': refined_relative.rotation().matrix(),
                            't': np.array([
                                float(refined_relative.x()),
                                float(refined_relative.y()),
                                float(refined_relative.z()),
                            ], dtype=np.float64),
                        }

                    (
                        motion_rejected,
                        motion_reason,
                        motion_translation,
                        motion_rotation_deg,
                        motion_velocity,
                    ) = self.check_vision_motion_gate(vision_rel_pose, corrected_camera_time)
                    metrics_row['motion_translation_m'] = motion_translation
                    if motion_rejected:
                        tracking_lost = True
                        metrics_row['dropped_reason'] = motion_reason

                metrics_row['tracking_lost'] = int(tracking_lost)

                if not tracking_lost:
                    prev_translation = np.array([
                        float(self.current_pose.x()),
                        float(self.current_pose.y()),
                        float(self.current_pose.z()),
                    ])
                    vision_pose = self.relative_pose_to_gtsam(vision_rel_pose)
                    if vision_abs_pose is not None:
                        self.current_pose = self.copy_pose(vision_abs_pose)
                    else:
                        self.current_pose = self.current_pose.compose(vision_pose)
                    self.last_vo_translation = np.array(vision_rel_pose['t'], dtype=np.float64)
                    current_translation = np.array([
                        float(self.current_pose.x()),
                        float(self.current_pose.y()),
                        float(self.current_pose.z()),
                    ])
                    published_pose = self.output_pose(advance=True)
                    published_translation = np.array([
                        float(published_pose.x()),
                        float(published_pose.y()),
                        float(published_pose.z()),
                    ])
                    metrics_row['pose_x_m'] = float(published_translation[0])
                    metrics_row['pose_y_m'] = float(published_translation[1])
                    metrics_row['pose_z_m'] = float(published_translation[2])
                    current_quaternion = R_scipy.from_matrix(
                        published_pose.rotation().matrix()
                    ).as_quat()
                    metrics_row['pose_qx'] = float(current_quaternion[0])
                    metrics_row['pose_qy'] = float(current_quaternion[1])
                    metrics_row['pose_qz'] = float(current_quaternion[2])
                    metrics_row['pose_qw'] = float(current_quaternion[3])
                    dt = max(1e-6, (corrected_camera_time - self.last_image_time) * 1e-9)
                    self.current_velocity = (current_translation - prev_translation) / dt

                    self.consecutive_failures = 0
                    metrics_row['vio_updated'] = 1
                    odom_msg = self.publish_odometry_and_tf(
                        left_msg.header.stamp,
                        pose=published_pose,
                    )

                    if odom_msg is None:
                        metrics_row['dropped_reason'] = 'vision_only_nan_reset'
                        metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
                        self._write_metrics_row(metrics_row)
                        self._reset_vio_system('Vision-only pose NaN/Inf')
                        return

                    self.frame_index += 1
                    self.get_logger().info(
                        f'VO 업데이트 성공! 다음 프레임 인덱스: {self.frame_index} '
                        f'(PnP Inliers: {inlier_count})',
                        throttle_duration_sec=1.0,
                    )
                else:
                    self.consecutive_failures += 1
                    if motion_rejected:
                        self.get_logger().warn(
                            f'프레임 {self.frame_index} VO 점프 감지로 업데이트 스킵 '
                            f'({motion_reason}, 이동={motion_translation:.3f}m, '
                            f'회전={motion_rotation_deg:.2f}deg, 속도={motion_velocity:.2f}m/s). '
                            f'연속 실패: {self.consecutive_failures}/{self.max_consecutive_failures}'
                        )
                    else:
                        self.get_logger().warn(
                            f'프레임 {self.frame_index}의 비전 품질 낮음 '
                            f'(Inliers: {inlier_count})! 연속 실패: '
                            f'{self.consecutive_failures}/{self.max_consecutive_failures}'
                        )
                    if self.publish_current_cloud and self.clear_current_cloud_on_tracking_lost:
                        self.publish_camera_point_cloud(
                            np.empty((0, 3), dtype=np.float32),
                            left_msg.header.stamp
                        )
                    if self.consecutive_failures >= self.max_consecutive_failures:
                        if not metrics_row['dropped_reason']:
                            metrics_row['dropped_reason'] = 'vision_only_tracking_lost'
                        metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
                        self._write_metrics_row(metrics_row)
                        self._reset_vio_system('Vision-only tracking lost')
                        return

                self.last_image_time = corrected_camera_time
                self.prev_left_data = curr_left_data
                if metrics_row.get('vio_updated') == 1:
                    self.tracking_frames.append({
                        'frame_index': self.frame_index - 1,
                        'left_data': curr_left_data,
                        'pose': self.copy_pose(self.current_pose),
                    })

                odom_msg = locals().get('odom_msg')
                if odom_msg is not None:
                    valid_3d_points = curr_left_data['points_3d'][~np.isnan(curr_left_data['points_3d']).any(axis=1)]
                    filtered_map_points = self.filter_map_points(valid_3d_points)
                    metrics_row['filtered_map_points'] = int(filtered_map_points.shape[0])
                    publish_points = (
                        filtered_map_points
                        if self.current_cloud_use_filtered_points
                        else valid_3d_points
                    )
                    if self.publish_current_cloud:
                        self.publish_camera_point_cloud(publish_points, odom_msg.header.stamp)
                    (
                        add_keyframe,
                        keyframe_reason,
                        keyframe_translation,
                        keyframe_rotation_deg,
                    ) = self.should_add_keyframe(
                        inlier_count,
                        pnp_reprojection_error,
                        stereo_epipolar_error,
                        filtered_map_points
                    )
                    if add_keyframe:
                        self.keyframe_count += 1
                        added_voxels = self.add_camera_points_to_map(filtered_map_points)
                        self.last_keyframe_pose = self.copy_pose(self.current_pose)
                        metrics_row['keyframe_added'] = 1
                        metrics_row['map_points_added'] = int(added_voxels)
                        loop = self.register_keyframe_for_loop_closure(
                            curr_left_data,
                            inlier_count,
                            filtered_map_points,
                        )
                        loop_candidate_status = self.last_loop_candidate_status
                        metrics_row['loop_candidate_status'] = loop_candidate_status.get('status', '')
                        metrics_row['loop_candidate_count'] = loop_candidate_status.get('candidate_count', 0)
                        metrics_row['loop_best_score'] = loop_candidate_status.get('best_score', '')
                        metrics_row['loop_best_keyframe_id'] = loop_candidate_status.get('best_keyframe_id', '')
                        metrics_row['loop_candidates_over_threshold'] = loop_candidate_status.get(
                            'over_threshold',
                            0,
                        )
                        if loop is not None:
                            metrics_row['loop_closure_detected'] = 1
                            metrics_row['loop_closure_score'] = float(loop['score'])
                            metrics_row['loop_closure_keyframe_id'] = int(loop['from_id'])
                            metrics_row['loop_closure_inliers'] = int(loop['geometric_inliers'])
                            metrics_row['loop_closure_reprojection_error_px'] = loop['reprojection_error']
                            metrics_row['pose_graph_optimized'] = int(loop.get('pose_graph_optimized', False))
                            pose_graph_status = loop.get('pose_graph_status', {})
                            metrics_row['pose_graph_status'] = pose_graph_status.get('status', '')
                            metrics_row['pose_graph_latest_correction_m'] = pose_graph_status.get(
                                'latest_correction_m',
                                '',
                            )
                            metrics_row['pose_graph_latest_correction_deg'] = pose_graph_status.get(
                                'latest_correction_deg',
                                '',
                            )
                            metrics_row['pose_graph_max_keyframe_correction_m'] = pose_graph_status.get(
                                'max_keyframe_correction_m',
                                '',
                            )
                        self.publish_map_callback()
                        self.get_logger().info(
                            f'Keyframe #{self.keyframe_count} 추가 '
                            f'({keyframe_reason}, 이동={keyframe_translation:.3f}m, '
                            f'회전={keyframe_rotation_deg:.2f}deg, '
                            f'필터통과={filtered_map_points.shape[0]} points)'
                        )
                    else:
                        self.get_logger().debug(
                            f'Keyframe skip: {keyframe_reason}, '
                            f'이동={keyframe_translation:.3f}m, '
                            f'회전={keyframe_rotation_deg:.2f}deg, '
                            f'필터통과={filtered_map_points.shape[0]} points'
                        )

                metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
                metrics_row['consecutive_failures'] = self.consecutive_failures
                metrics_row['map_points'] = len(self.map_points_dict)
                self._write_metrics_row(metrics_row)
                return

            # 6. IMU 사전 적분 및 비전-IMU 융합 그래프 최적화
            if self.last_image_time is not None:
                # --- 데이터 준비 ---
                imu_block = [(t, m) for t, m in self.imu_buffer if self.last_image_time < t <= corrected_camera_time]
                self.imu_buffer = [(t, m) for t, m in self.imu_buffer if t > corrected_camera_time]

                # --- 데이터 품질 검사 및 VIO 업데이트 결정 ---
                tracking_lost = vision_rel_pose is None or inlier_count < self.min_inliers_for_update
                imu_data_available = len(imu_block) > 0
                should_update_vio = not tracking_lost and imu_data_available
                metrics_row['imu_samples'] = len(imu_block)
                metrics_row['tracking_lost'] = int(tracking_lost)
                
                if should_update_vio:
                    # --- VIO 업데이트 (Happy Path) ---
                    # VIO 업데이트가 성공하면 실패 카운터를 리셋합니다.
                    self.consecutive_failures = 0
                    metrics_row['vio_updated'] = 1

                    if self.frame_index == 0:
                        prior_pose = self.current_pose 
                        prior_vel = self.current_velocity
                        prior_bias = self.current_bias

                        pose_noise = gtsam.noiseModel.Diagonal.Sigmas(np.ones(6) * 0.1)
                        vel_noise = gtsam.noiseModel.Isotropic.Sigma(3, 0.1)
                        # 초기에는 바이어스를 0으로 강하게 제약합니다.
                        bias_noise = gtsam.noiseModel.Isotropic.Sigma(6, 1e-8)

                        self.graph.add(gtsam.PriorFactorPose3(X(0), prior_pose, pose_noise))
                        self.graph.add(gtsam.PriorFactorVector(V(0), prior_vel, vel_noise))
                        self.graph.add(gtsam.PriorFactorConstantBias(B(0), prior_bias, bias_noise))
                        
                        self.initial_values.insert(X(0), prior_pose)
                        self.initial_values.insert(V(0), prior_vel)
                        self.initial_values.insert(B(0), prior_bias)

                    last_t = self.last_image_time
                    for t, msg in imu_block:
                        dt = (t - last_t) * 1e-9
                        # dt가 0보다 크고 0.5초(500ms) 미만일 때만 정상으로 간주
                        if 0 < dt < 0.5: 
                            raw_acc = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
                            raw_gyro = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])

                            # IMU 좌표계 -> 카메라 좌표계로 변환
                            acc = self.imu_cam_rot_matrix @ raw_acc
                            gyro = self.imu_cam_rot_matrix @ raw_gyro
                            self.imu_preintegrator.integrateMeasurement(acc, gyro, dt)
                        last_t = t
                    
                    # 마지막 IMU 데이터부터 현재 카메라 이미지까지의 빈틈(Gap) 적분
                    dt_gap = (corrected_camera_time - last_t) * 1e-9
                    if 0 < dt_gap < 0.5 and len(imu_block) > 0:
                        _, last_msg = imu_block[-1]
                        raw_acc = np.array([last_msg.linear_acceleration.x, last_msg.linear_acceleration.y, last_msg.linear_acceleration.z])
                        raw_gyro = np.array([last_msg.angular_velocity.x, last_msg.angular_velocity.y, last_msg.angular_velocity.z])
                        acc = self.imu_cam_rot_matrix @ raw_acc
                        gyro = self.imu_cam_rot_matrix @ raw_gyro
                        self.imu_preintegrator.integrateMeasurement(acc, gyro, dt_gap)

                    imu_factor = gtsam.ImuFactor(
                        X(self.frame_index), V(self.frame_index),
                        X(self.frame_index + 1), V(self.frame_index + 1),
                        B(self.frame_index), self.imu_preintegrator
                    )
                    self.graph.add(imu_factor)

                    # 지정된 프레임 수 이후부터 IMU 바이어스 추정을 시작합니다.
                    if self.frame_index >= self.initial_frames_no_bias_estimation:
                        # IMU Bias의 Random Walk 모델링 (B(i)와 B(i+1) 연결)
                        bias_dt = max(1e-6, (corrected_camera_time - self.last_image_time) * 1e-9)
                        bias_sigmas = np.array(
                            [self.acc_random_walk] * 3 + [self.gyro_random_walk] * 3,
                            dtype=float
                        ) * np.sqrt(bias_dt)
                        bias_rw_noise = gtsam.noiseModel.Diagonal.Sigmas(bias_sigmas)
                        self.graph.add(gtsam.BetweenFactorConstantBias(
                            B(self.frame_index), B(self.frame_index + 1), gtsam.imuBias.ConstantBias(), bias_rw_noise
                        ))
                    else:
                        # 초기 프레임 동안은 바이어스를 0으로 강하게 제약합니다.
                        # 이렇게 하면 최적화기는 바이어스를 추정하려 하지 않고, Pose와 Velocity에 집중합니다.
                        zero_bias_noise = gtsam.noiseModel.Isotropic.Sigma(6, 1e-8)
                        self.graph.add(gtsam.PriorFactorConstantBias(
                            B(self.frame_index + 1), gtsam.imuBias.ConstantBias(), zero_bias_noise
                        ))

                    # 이전 상태와 현재 Bias를 이용해 다음 상태(Pose, Vel) 예측
                    nav_state = gtsam.NavState(self.current_pose, self.current_velocity)
                    predicted_nav_state = self.imu_preintegrator.predict(nav_state, self.current_bias)

                    self.initial_values.insert(X(self.frame_index + 1), predicted_nav_state.pose())
                    self.initial_values.insert(V(self.frame_index + 1), predicted_nav_state.velocity())
                    self.initial_values.insert(B(self.frame_index + 1), self.current_bias)

                    # PnP RANSAC 인라이어(inlier) 수를 기준으로 비전 측정치의 신뢰도를 판단합니다.
                    if vision_rel_pose is not None: # 위에서 이미 inlier_count와 pose 존재 여부를 체크했으므로, 여기서는 pose가 None이 아닌지만 확인
                        gtsam_vision_pose = gtsam.Pose3(gtsam.Rot3(vision_rel_pose['R']), 
                                                        gtsam.Point3(vision_rel_pose['t'][0], vision_rel_pose['t'][1], vision_rel_pose['t'][2]))
                        
                        # 비전 측정치의 노이즈 모델을 동적으로 조절합니다.
                        if inlier_count < 20:
                            # 인라이어 수가 적으면(신뢰도 낮음), 매우 높은 불확실성(노이즈)을 부여합니다.
                            # 이렇게 하면 최적화기는 이 측정치를 거의 무시하고 IMU 예측에 더 의존하게 됩니다.
                            vision_noise = gtsam.noiseModel.Diagonal.Sigmas(np.ones(6) * 10.0)
                        else:
                            # 인라이어 수가 많으면(신뢰도 높음), 신뢰도에 비례하는 노이즈를 부여합니다.
                            noise_sigma = max(0.01, 5.0 / inlier_count)
                            vision_noise = gtsam.noiseModel.Diagonal.Sigmas(np.ones(6) * noise_sigma)
                        
                        self.graph.add(gtsam.BetweenFactorPose3(
                            X(self.frame_index), X(self.frame_index + 1), gtsam_vision_pose, vision_noise
                        ))
                        self.get_logger().info(
                            f'>> 비전 BetweenFactor 추가 완료 (PnP Inliers: {inlier_count})',
                            throttle_duration_sec=1.0,
                        )
                    
                    # iSAM2 업데이트 및 최적화 실행
                    self.isam2.update(self.graph, self.initial_values)
                    self.isam2.update()

                    result = self.isam2.calculateEstimate()

                    self.current_pose = result.atPose3(X(self.frame_index + 1))
                    self.current_velocity = result.atVector(V(self.frame_index + 1))
                    self.current_bias = result.atConstantBias(B(self.frame_index + 1))

                    # 최신 Bias로 IMU 사전 적분기 초기화 (매 스텝마다 수행)
                    self.imu_preintegrator.resetIntegrationAndSetBias(self.current_bias)
                    
                    # 다음 턴을 위해 비우기
                    self.graph.resize(0)
                    self.initial_values.clear()

                    angular_velocity = None
                    if len(imu_block) > 0:
                        _, last_msg = imu_block[-1]
                        raw_gyro = np.array([last_msg.angular_velocity.x, last_msg.angular_velocity.y, last_msg.angular_velocity.z])
                        angular_velocity = self.imu_cam_rot_matrix @ raw_gyro

                    odom_msg = self.publish_odometry_and_tf(
                        left_msg.header.stamp,
                        angular_velocity=angular_velocity
                    )
                    if odom_msg is None:
                        metrics_row['dropped_reason'] = 'gtsam_nan_reset'
                        metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
                        metrics_row['consecutive_failures'] = self.consecutive_failures
                        metrics_row['map_points'] = len(self.map_points_dict)
                        self._write_metrics_row(metrics_row)
                        self._reset_vio_system("GTSAM optimization returned NaN/Inf")
                        return

                    # --- [추가] 맵 포인트 업데이트 ---
                    if self.enable_mapping:
                        # 현재 프레임에서 생성된 3D 포인트 (카메라 좌표계 기준)
                        new_points_cam = curr_left_data['points_3d'][~np.isnan(curr_left_data['points_3d']).any(axis=1)]
                        if new_points_cam.shape[0] > 0:
                            # 현재 추정된 포즈를 사용하여 월드 좌표계로 변환
                            R_world_cam = self.current_pose.rotation().matrix()
                            t_world_cam = self.current_pose.translation().reshape(3, 1)
                            
                            # (3, N) 형태로 변환 후 행렬 연산, 다시 (N, 3)으로 복원
                            points_world = (R_world_cam @ new_points_cam.T + t_world_cam).T
                            
                            # Voxel Grid Downsampling: 새로운 포인트들을 맵에 추가/갱신
                            for point in points_world:
                                voxel_idx = tuple(np.floor(point / self.map_voxel_size).astype(int))
                                self.map_points_dict[voxel_idx] = point
                            self.get_logger().info(f"맵에 {new_points_cam.shape[0]}개의 새로운 포인트 추가. 현재 맵 크기: {len(self.map_points_dict)}", throttle_duration_sec=1.0)

                    self.frame_index += 1
                    self.get_logger().info(
                        f'VIO 업데이트 성공! 다음 프레임 인덱스: {self.frame_index}',
                        throttle_duration_sec=1.0,
                    )

                else:
                    # --- VIO 업데이트 건너뛰기 (Tracking Lost or No IMU) ---
                    self.consecutive_failures += 1
                    if tracking_lost:
                        self.get_logger().warn(f'프레임 {self.frame_index}의 비전 품질 낮음 (Inliers: {inlier_count})! 연속 실패: {self.consecutive_failures}/{self.max_consecutive_failures}')
                    elif not imu_data_available:
                        self.get_logger().warn(f'경고: 현재 프레임에 해당하는 IMU 데이터가 없습니다! 연속 실패: {self.consecutive_failures}/{self.max_consecutive_failures}')
                    
                    if self.consecutive_failures >= self.max_consecutive_failures:
                        reason = "연속된 트래킹 실패" if tracking_lost else "연속된 IMU 데이터 누락"
                        metrics_row['dropped_reason'] = reason
                        metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
                        metrics_row['consecutive_failures'] = self.consecutive_failures
                        metrics_row['map_points'] = len(self.map_points_dict)
                        self._write_metrics_row(metrics_row)
                        self._reset_vio_system(reason)
                        # 리셋 후에는 다음 프레임부터 새로 시작해야 하므로, 현재 콜백을 종료합니다.
                        # last_image_time과 prev_left_data는 리셋 함수에서 None으로 설정되었고,
                        # 이 return 문으로 인해 콜백 마지막의 갱신 로직이 실행되지 않습니다.
                        return

            # 7. 데이터 및 타임스탬프 갱신하여 다음 턴 준비
            self.last_image_time = corrected_camera_time
            self.prev_left_data = curr_left_data

            # --- [추가] 3D 포인트 클라우드 RViz 시각화용 발행 ---
            # VIO가 성공적으로 업데이트 된 프레임의 3D 포인트만 발행합니다.
            odom_msg = locals().get('odom_msg')
            if self.publish_current_cloud and odom_msg is not None:
                # NaN 값을 가진 (삼각측량 실패) 포인터를 필터링합니다.
                valid_3d_points = curr_left_data['points_3d'][~np.isnan(curr_left_data['points_3d']).any(axis=1)]
                
                self.get_logger().debug(f"생성된 유효 3D 포인트 수 (카메라 프레임): {valid_3d_points.shape[0]}")
                if valid_3d_points.shape[0] > 0:
                    self.publish_camera_point_cloud(valid_3d_points, odom_msg.header.stamp)

            metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
            metrics_row['consecutive_failures'] = self.consecutive_failures
            metrics_row['map_points'] = len(self.map_points_dict)
            self._write_metrics_row(metrics_row)

        except (Exception, RuntimeError) as e:
            import traceback
            self.get_logger().error(f'Error processing frames:\n{traceback.format_exc()}')
            self._reset_vio_system(f"런타임 에러 ({type(e).__name__})")

def main(args=None):
    rclpy.init(args=args)
    node = StereoTensorPipeline()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info('키보드 인터럽트 수신, 노드 종료 중...')
        pass
    finally:
        # ROS 2 리소스 정리
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
