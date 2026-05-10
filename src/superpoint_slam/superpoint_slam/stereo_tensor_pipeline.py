import rclpy
from rclpy.node import Node
import message_filters
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Header, String
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from cv_bridge import CvBridge
import csv
import os
import time
import torch
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import PointCloud2, PointField
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
from tf2_ros import TransformBroadcaster
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

import gtsam
from gtsam.symbol_shorthand import X, V, B

from superpoint_slam.models.superpoint import SuperPoint
from superpoint_slam.models.superglue import SuperGlue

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
        self.sp_max_keypoints = self.vins_max_cnt if self.vins_max_cnt > 0 else configured_max_keypoints
        self.sp_keypoint_threshold = self.declare_parameter('superpoint.keypoint_threshold', 0.005).value
        self.sg_match_threshold = self.declare_parameter('superglue.match_threshold', 0.15).value
        self.sg_sinkhorn_iterations = self.declare_parameter('superglue.sinkhorn_iterations', 10).value
        self.input_qos_depth = max(1, int(self.declare_parameter('processing.input_qos_depth', 1).value))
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
        self.min_inliers_for_update = max(8, int(self.declare_parameter('vio.min_inliers_for_update', 12).value))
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
            'stereo_matches',
            'stereo_epipolar_error_px',
            'valid_depth_points',
            'depth_median_m',
            'temporal_matches',
            'pnp_inliers',
            'pnp_reprojection_error_px',
            'imu_samples',
            'tracking_lost',
            'vio_updated',
            'consecutive_failures',
            'keyframe_added',
            'map_points_added',
            'filtered_map_points',
            'map_points',
            'loop_closure_detected',
            'loop_closure_score',
            'loop_closure_keyframe_id',
            'calibration_status',
            'calibration_warnings',
        ]
        self._init_metrics_logger()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f'Using device: {self.device}')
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
        self.superglue = SuperGlue(superglue_config).to(self.device).eval()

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
        self.current_velocity = np.zeros(3)
        self.current_bias = gtsam.imuBias.ConstantBias()
        self.frame_index = 0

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

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=self.input_qos_depth,
            reliability=ReliabilityPolicy.BEST_EFFORT,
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

        self.match_pub = self.create_publisher(Image, '/camera/stereo_matches', 1)
        self.odom_pub = self.create_publisher(Odometry, '/camera/odometry', 1)
        self.point_cloud_pub = self.create_publisher(PointCloud2, '/camera/point_cloud', 1)
        self.world_point_cloud_pub = self.create_publisher(PointCloud2, '/world/point_cloud', 1)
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
        self.vo_max_rotation_per_frame_deg = float(
            self.declare_parameter('vo.max_rotation_per_frame_deg', 0.0).value
        )
        self.vo_max_velocity_mps = float(
            self.declare_parameter('vo.max_velocity_mps', 0.0).value
        )

        self.loop_closure_enabled = bool(self.declare_parameter('loop_closure.enable', True).value)
        self.loop_similarity_threshold = float(self.declare_parameter('loop_closure.similarity_threshold', 0.88).value)
        self.loop_min_keyframe_gap = int(self.declare_parameter('loop_closure.min_keyframe_gap', 10).value)
        self.loop_max_candidates = int(self.declare_parameter('loop_closure.max_candidates', 200).value)
        self.loop_min_visual_inliers = int(self.declare_parameter('loop_closure.min_visual_inliers', 80).value)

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
        self.loop_edges = []
        self.loop_marker_id = 0
        self.last_calibration_diag_time = 0.0
        self.latest_calibration_status = 'UNKNOWN'
        self.latest_calibration_warnings = ''
        self.trajectory_msg = Path()
        self.trajectory_msg.header.frame_id = self.world_frame_id
        self.save_map_srv = self.create_service(Trigger, '/save_map', self.save_map_callback)
        self.clear_map_srv = self.create_service(Trigger, '/clear_map', self.clear_map_callback)
        self.save_trajectory_srv = self.create_service(Trigger, '/save_trajectory', self.save_trajectory_callback)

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
            'stereo_matches': 0,
            'stereo_epipolar_error_px': '',
            'valid_depth_points': 0,
            'depth_median_m': '',
            'temporal_matches': 0,
            'pnp_inliers': 0,
            'pnp_reprojection_error_px': '',
            'imu_samples': 0,
            'tracking_lost': '',
            'vio_updated': 0,
            'consecutive_failures': self.consecutive_failures,
            'keyframe_added': 0,
            'map_points_added': 0,
            'filtered_map_points': 0,
            'map_points': len(self.map_points_dict),
            'loop_closure_detected': 0,
            'loop_closure_score': '',
            'loop_closure_keyframe_id': '',
            'calibration_status': self.latest_calibration_status,
            'calibration_warnings': self.latest_calibration_warnings,
        }

    def _write_metrics_row(self, row):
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
        self.consecutive_failures = 0 # Reset failure counter
        self.last_keyframe_pose = None
        self.trajectory_msg = Path()
        self.trajectory_msg.header.frame_id = self.world_frame_id
        self.keyframes.clear()
        self.loop_edges.clear()
        self.publish_loop_markers(clear=True)
        
        # Reset to initial pose, velocity, and bias
        self.current_pose = gtsam.Pose3()
        self.current_velocity = np.zeros(3)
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
        self.loop_edges.clear()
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

        if self.vo_max_translation_per_frame > 0.0 and translation > self.vo_max_translation_per_frame:
            return True, 'vision_only_translation_jump', translation, rotation_deg, velocity
        if self.vo_max_rotation_per_frame_deg > 0.0 and rotation_deg > self.vo_max_rotation_per_frame_deg:
            return True, 'vision_only_rotation_jump', translation, rotation_deg, velocity
        if self.vo_max_velocity_mps > 0.0 and velocity > self.vo_max_velocity_mps:
            return True, 'vision_only_velocity_jump', translation, rotation_deg, velocity

        return False, '', translation, rotation_deg, velocity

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

        R_world_cam = self.current_pose.rotation().matrix()
        t_world_cam = np.array([
            float(self.current_pose.x()),
            float(self.current_pose.y()),
            float(self.current_pose.z()),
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

    def detect_loop_closure(self, keyframe):
        if not self.loop_closure_enabled or keyframe['descriptor'] is None:
            return None
        if len(self.keyframes) <= self.loop_min_keyframe_gap:
            return None

        candidates = self.keyframes[:-self.loop_min_keyframe_gap]
        if self.loop_max_candidates > 0:
            candidates = candidates[-self.loop_max_candidates:]

        best_candidate = None
        best_score = -1.0
        for candidate in candidates:
            descriptor = candidate.get('descriptor')
            if descriptor is None or descriptor.shape != keyframe['descriptor'].shape:
                continue
            score = float(np.dot(keyframe['descriptor'], descriptor))
            if score > best_score:
                best_score = score
                best_candidate = candidate

        if best_candidate is None or best_score < self.loop_similarity_threshold:
            return None

        return {
            'from_id': int(best_candidate['id']),
            'to_id': int(keyframe['id']),
            'score': best_score,
            'from_position': best_candidate['position'],
            'to_position': keyframe['position'],
        }

    def register_keyframe_for_loop_closure(self, left_data, inlier_count):
        if not self.loop_closure_enabled or inlier_count < self.loop_min_visual_inliers:
            return None

        keyframe = {
            'id': self.keyframe_count,
            'pose': self.copy_pose(self.current_pose),
            'position': self.pose_to_world_position(self.current_pose),
            'descriptor': self.make_global_descriptor(left_data),
        }
        loop = self.detect_loop_closure(keyframe)
        self.keyframes.append(keyframe)

        if loop is not None:
            self.loop_edges.append(loop)
            self.publish_loop_markers()
            self.get_logger().warn(
                f"Loop closure 후보 감지: keyframe {loop['from_id']} -> {loop['to_id']} "
                f"(score={loop['score']:.3f})"
            )

        return loop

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

    def publish_trajectory(self, odom_msg):
        pose_msg = PoseStamped()
        pose_msg.header = odom_msg.header
        pose_msg.pose = odom_msg.pose.pose

        self.trajectory_msg.header = odom_msg.header
        self.trajectory_msg.poses.append(pose_msg)
        if self.trajectory_max_length > 0 and len(self.trajectory_msg.poses) > self.trajectory_max_length:
            self.trajectory_msg.poses = self.trajectory_msg.poses[-self.trajectory_max_length:]

        self.trajectory_pub.publish(self.trajectory_msg)

    def publish_odometry_and_tf(self, stamp, angular_velocity=None):
        odom_msg = Odometry()
        odom_msg.header.stamp = stamp
        odom_msg.header.frame_id = self.world_frame_id

        R_mat = self.current_pose.rotation().matrix()
        if np.isnan(R_mat).any() or np.isinf(R_mat).any():
            self.get_logger().error('GTSAM/VO pose contains NaN or Inf rotation')
            return None

        t_vec = np.array([
            float(self.current_pose.x()),
            float(self.current_pose.y()),
            float(self.current_pose.z()),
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

            # 최적화 1: uint8 상태로 GPU에 업로드 후 병렬 연산으로 타입 변환 및 정규화 (대역폭 절약)
            left_tensor = torch.from_numpy(left_cv).unsqueeze(0).unsqueeze(0).to(self.device, non_blocking=True).float() / 255.0
            right_tensor = torch.from_numpy(right_cv).unsqueeze(0).unsqueeze(0).to(self.device, non_blocking=True).float() / 255.0

            # 최적화 2: AMP(혼합 정밀도)를 적용하여 GPU 텐서 코어 가속 및 VRAM 최적화
            with torch.no_grad(), torch.autocast(device_type=self.device.type):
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
                sg_stereo_data = {
                    'image0': curr_left_data['image'],       'image1': curr_right_data['image'],
                    'keypoints0': curr_left_data['keypoints'],   'keypoints1': curr_right_data['keypoints'],
                    'descriptors0': curr_left_data['descriptors'],'descriptors1': curr_right_data['descriptors'],
                    'scores0': curr_left_data['scores'],       'scores1': curr_right_data['scores'],
                }
                pred_stereo = self.superglue(sg_stereo_data)
                
                matches_stereo = pred_stereo['matches0'][0].cpu().numpy()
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
                    
                    # Z = f * B / d, X = (x - cx) * Z / f, Y = (y - cy) * Z / f
                    Z_3d = self.fx * self.baseline / disparities[valid_disp]
                    X_3d = (left_matched[valid_disp, 0] - self.cx) * Z_3d / self.fx
                    Y_3d = (left_matched[valid_disp, 1] - self.cy) * Z_3d / self.fy
                    valid_depth_count = int(np.sum(valid_disp))
                    metrics_row['valid_depth_points'] = valid_depth_count
                    if Z_3d.size > 0:
                        depth_median = float(np.median(Z_3d))
                        metrics_row['depth_median_m'] = depth_median
                    
                    valid_indices = np.where(valid_stereo)[0][valid_disp]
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

                # 5. [시간 매칭] 과거 왼쪽 ↔ 현재 왼쪽 (로봇의 이동 궤적 추적용)
                temporal_match_count = 0
                vision_rel_pose = None
                inlier_count = 0
                pnp_reprojection_error = None
                
                if self.prev_left_data is not None:
                    sg_temporal_data = {
                        'image0': self.prev_left_data['image'],       'image1': curr_left_data['image'],
                        'keypoints0': self.prev_left_data['keypoints'],   'keypoints1': curr_left_data['keypoints'],
                        'descriptors0': self.prev_left_data['descriptors'],'descriptors1': curr_left_data['descriptors'],
                        'scores0': self.prev_left_data['scores'],       'scores1': curr_left_data['scores'],
                    }
                    pred_temporal = self.superglue(sg_temporal_data)
                    matches_temporal = pred_temporal['matches0'][0].cpu().numpy()
                    temporal_match_count = np.sum(matches_temporal > -1)
                    metrics_row['temporal_matches'] = int(temporal_match_count)

                    # --- 5-1. 비전 기반의 3D-2D Relative Pose 추정 (PnP) ---
                    if temporal_match_count >= 8:
                        valid_temporal = matches_temporal > -1
                        
                        # 과거 프레임의 3D 포인트 (obj_pts)와 현재 프레임의 2D 포인트 (img_pts) 수집
                        prev_3d = self.prev_left_data['points_3d'][valid_temporal]
                        curr_2d = curr_left_data['keypoints'][0].cpu().numpy()[matches_temporal[valid_temporal]]
                        
                        # 3D 좌표가 NaN이 아닌(스테레오 매칭이 성공했던) 점들만 필터링
                        valid_3d_mask = ~np.isnan(prev_3d[:, 0])
                        obj_pts = prev_3d[valid_3d_mask]
                        img_pts = curr_2d[valid_3d_mask]
                        
                        if len(obj_pts) >= 8:
                            K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])
                            dist_coeffs = np.zeros(4) # 왜곡 보정된 이미지라 가정
                            
                            # PnP 알고리즘 수행 (실제 스케일이 반영된 R, t 반환)
                            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                                obj_pts, img_pts, K, dist_coeffs, 
                                reprojectionError=3.0, iterationsCount=100, confidence=0.99
                            )
                            
                            if success and inliers is not None:
                                inlier_count = len(inliers)
                                metrics_row['pnp_inliers'] = int(inlier_count)
                                inlier_indices = inliers.reshape(-1)
                                projected_pts, _ = cv2.projectPoints(
                                    obj_pts[inlier_indices],
                                    rvec,
                                    tvec,
                                    K,
                                    dist_coeffs
                                )
                                projected_pts = projected_pts.reshape(-1, 2)
                                reproj_errors = np.linalg.norm(projected_pts - img_pts[inlier_indices], axis=1)
                                pnp_reprojection_error = float(np.mean(reproj_errors))
                                metrics_row['pnp_reprojection_error_px'] = pnp_reprojection_error
                                R_pnp, _ = cv2.Rodrigues(rvec)
                                
                                # PnP의 결과는 World(과거 프레임) -> Camera(현재 프레임) 변환.
                                # GTSAM BetweenFactor는 과거(X(i)) -> 현재(X(i+1))의 상대적 이동을 요구하므로 역변환 계산.
                                R_rel = R_pnp.T
                                t_rel = (-R_pnp.T @ tvec).flatten()
                                vision_rel_pose = {'R': R_rel, 't': t_rel}

                # 터미널에 두 가지 매칭 결과를 한눈에 출력
                self.get_logger().info(f'[프레임 {self.frame_index}] 매칭 완료 -> 시간(이동 궤적): {temporal_match_count}개 | 공간(장애물 깊이): {stereo_match_count}개')

            if self.last_image_time is not None and not self.vins_imu_enabled:
                tracking_lost = vision_rel_pose is None or inlier_count < self.min_inliers_for_update
                metrics_row['imu_samples'] = 0
                motion_rejected = False
                motion_reason = ''
                motion_translation = 0.0
                motion_rotation_deg = 0.0
                motion_velocity = 0.0

                if not tracking_lost:
                    (
                        motion_rejected,
                        motion_reason,
                        motion_translation,
                        motion_rotation_deg,
                        motion_velocity,
                    ) = self.check_vision_motion_gate(vision_rel_pose, corrected_camera_time)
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
                    vision_pose = gtsam.Pose3(
                        gtsam.Rot3(vision_rel_pose['R']),
                        gtsam.Point3(
                            vision_rel_pose['t'][0],
                            vision_rel_pose['t'][1],
                            vision_rel_pose['t'][2],
                        )
                    )
                    self.current_pose = self.current_pose.compose(vision_pose)
                    current_translation = np.array([
                        float(self.current_pose.x()),
                        float(self.current_pose.y()),
                        float(self.current_pose.z()),
                    ])
                    dt = max(1e-6, (corrected_camera_time - self.last_image_time) * 1e-9)
                    self.current_velocity = (current_translation - prev_translation) / dt

                    self.consecutive_failures = 0
                    metrics_row['vio_updated'] = 1
                    odom_msg = self.publish_odometry_and_tf(left_msg.header.stamp)

                    if odom_msg is None:
                        metrics_row['dropped_reason'] = 'vision_only_nan_reset'
                        metrics_row['processing_time_ms'] = (time.perf_counter() - callback_start) * 1000.0
                        self._write_metrics_row(metrics_row)
                        self._reset_vio_system('Vision-only pose NaN/Inf')
                        return

                    self.frame_index += 1
                    self.get_logger().info(
                        f'VO 업데이트 성공! 다음 프레임 인덱스: {self.frame_index} '
                        f'(PnP Inliers: {inlier_count})'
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
                        loop = self.register_keyframe_for_loop_closure(curr_left_data, inlier_count)
                        if loop is not None:
                            metrics_row['loop_closure_detected'] = 1
                            metrics_row['loop_closure_score'] = float(loop['score'])
                            metrics_row['loop_closure_keyframe_id'] = int(loop['from_id'])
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
                        self.get_logger().info(f'>> 비전 BetweenFactor 추가 완료 (PnP Inliers: {inlier_count})')
                    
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
                    self.get_logger().info(f'VIO 업데이트 성공! 다음 프레임 인덱스: {self.frame_index}')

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
