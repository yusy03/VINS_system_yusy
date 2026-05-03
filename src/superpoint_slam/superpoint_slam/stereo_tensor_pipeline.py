import rclpy
from rclpy.node import Node
import message_filters
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge
import torch
from nav_msgs.msg import Odometry
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
from rclpy.qos import qos_profile_sensor_data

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
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f'Using device: {self.device}')

        self.superpoint = SuperPoint({'superpoint': {'nms_radius': 4, 'keypoint_threshold': 0.005, 'max_keypoints': 1024}}).to(self.device).eval()
        self.superglue = SuperGlue({'superglue': {'weights': 'indoor', 'sinkhorn_iterations': 20, 'match_threshold': 0.2}}).to(self.device).eval()

        # 소프트웨어 시간 동기화를 위한 Time Offset 파라미터 (단위: 초)
        # (Kalibr 등으로 구한 카메라와 IMU의 시간차. 예: 카메라가 0.02초 늦게 들어온다면 0.02 입력)
        self.cam_imu_time_offset = self.declare_parameter('cam_imu_time_offset', 0.0).value

        # 카메라 내부 파라미터 및 스테레오 베이스라인 파라미터 (캘리브레이션 값으로 수정 필요)
        self.fx = self.declare_parameter('fx', 320.0).value
        self.fy = self.declare_parameter('fy', 320.0).value
        self.cx = self.declare_parameter('cx', 320.0).value
        self.cy = self.declare_parameter('cy', 240.0).value
        self.baseline = self.declare_parameter('baseline', 0.12).value  # 예: 12cm (0.12m)

        self.imu_buffer = [] 
        self.last_image_time = None 
        self.prev_left_data = None
        self.process_counter = 0
 

        # GTSAM iSAM2 최적화기 및 팩터 그래프 초기화
        self.isam2_params = gtsam.ISAM2Params()
        self.isam2_params.setRelinearizeThreshold(0.1)
        self.isam2 = gtsam.ISAM2(self.isam2_params)

        self.graph = gtsam.NonlinearFactorGraph()
        self.initial_values = gtsam.Values()
        
        # 현재 상태 추적용 변수
        self.current_pose = gtsam.Pose3()
        self.current_velocity = np.zeros(3)
        self.current_bias = gtsam.imuBias.ConstantBias()
        self.frame_index = 0

        imu_params = gtsam.PreintegrationParams.MakeSharedU(9.81)
        imu_params.setAccelerometerCovariance(np.eye(3) * 1e-3)
        imu_params.setGyroscopeCovariance(np.eye(3) * 1e-4)
        imu_params.setIntegrationCovariance(np.eye(3) * 1e-8)

        self.imu_preintegrator = gtsam.PreintegratedImuMeasurements(imu_params, self.current_bias)

        self.imu_cb_group = ReentrantCallbackGroup()
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data_raw', self.imu_callback, 10, callback_group=self.imu_cb_group
        )

        self.left_sub = message_filters.Subscriber(self, Image, '/left/image_raw', qos_profile=qos_profile_sensor_data)
        self.right_sub = message_filters.Subscriber(self, Image, '/right/image_raw', qos_profile=qos_profile_sensor_data)
        self.ts = message_filters.ApproximateTimeSynchronizer([self.left_sub, self.right_sub], queue_size=10, slop=0.05)
        self.ts.registerCallback(self.stereo_callback)

        self.match_pub = self.create_publisher(Image, '/camera/stereo_matches', 10)
        self.odom_pub = self.create_publisher(Odometry, '/camera/odometry', 10)

    def imu_callback(self, msg):
        t = rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds
        self.imu_buffer.append((t, msg))

    def stereo_callback(self, left_msg, right_msg):
        try:
            # 1. 소프트웨어 시간 보정 적용
            raw_camera_time = rclpy.time.Time.from_msg(left_msg.header.stamp).nanoseconds
            # offset(초)을 나노초로 변환하여 카메라 시간에 더해 IMU 시간축에 맞춤
            corrected_camera_time = raw_camera_time + int(self.cam_imu_time_offset * 1e9)

            # 2. 이미지 텐서 변환
            left_cv = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding='mono8')
            right_cv = self.bridge.imgmsg_to_cv2(right_msg, desired_encoding='mono8')

            left_cv = cv2.resize(left_cv, (640, 480), interpolation=cv2.INTER_AREA)
            right_cv = cv2.resize(right_cv, (640, 480), interpolation=cv2.INTER_AREA)

            # 최적화 1: uint8 상태로 GPU에 업로드 후 병렬 연산으로 타입 변환 및 정규화 (대역폭 절약)
            left_tensor = torch.from_numpy(left_cv).unsqueeze(0).unsqueeze(0).to(self.device, non_blocking=True).float() / 255.0
            right_tensor = torch.from_numpy(right_cv).unsqueeze(0).unsqueeze(0).to(self.device, non_blocking=True).float() / 255.0

            # 최적화 2: AMP(혼합 정밀도)를 적용하여 GPU 텐서 코어 가속 및 VRAM 최적화
            with torch.no_grad(), torch.autocast(device_type=self.device.type):
                # 3. SuperPoint 특징점 추출 (메모리에 있는 모델 1개 재사용)
                pred_left = self.superpoint({'image': left_tensor})
                pred_right = self.superpoint({'image': right_tensor})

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

                # --- 4-1. 스테레오 매칭을 이용한 3D 좌표(Triangulation) 계산 ---
                curr_3d_points = np.full((len(matches_stereo), 3), np.nan) # 매칭 안된 점은 NaN 처리
                if stereo_match_count > 0:
                    valid_stereo = matches_stereo > -1
                    kpts0_stereo = curr_left_data['keypoints'][0].cpu().numpy()
                    kpts1_stereo = curr_right_data['keypoints'][0].cpu().numpy()[matches_stereo[valid_stereo]]
                    
                    # 시차(Disparity) 계산: x0 - x1 (정렬된 스테레오 이미지라 가정)
                    disparities = kpts0_stereo[valid_stereo, 0] - kpts1_stereo[:, 0]
                    
                    # 노이즈로 인한 음수/0 시차 제거 (유효한 시차만 필터링)
                    valid_disp = disparities > 0.1
                    
                    # Z = f * B / d, X = (x - cx) * Z / f, Y = (y - cy) * Z / f
                    Z_3d = self.fx * self.baseline / disparities[valid_disp]
                    X_3d = (kpts0_stereo[valid_stereo][valid_disp, 0] - self.cx) * Z_3d / self.fx
                    Y_3d = (kpts0_stereo[valid_stereo][valid_disp, 1] - self.cy) * Z_3d / self.fy
                    
                    valid_indices = np.where(valid_stereo)[0][valid_disp]
                    curr_3d_points[valid_indices] = np.column_stack((X_3d, Y_3d, Z_3d))
                
                curr_left_data['points_3d'] = curr_3d_points

                # 5. [시간 매칭] 과거 왼쪽 ↔ 현재 왼쪽 (로봇의 이동 궤적 추적용)
                temporal_match_count = 0
                vision_rel_pose = None
                inlier_count = 0
                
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
                                R_pnp, _ = cv2.Rodrigues(rvec)
                                
                                # PnP의 결과는 World(과거 프레임) -> Camera(현재 프레임) 변환.
                                # GTSAM BetweenFactor는 과거(X(i)) -> 현재(X(i+1))의 상대적 이동을 요구하므로 역변환 계산.
                                R_rel = R_pnp.T
                                t_rel = (-R_pnp.T @ tvec).flatten()
                                vision_rel_pose = {'R': R_rel, 't': t_rel}

                # 터미널에 두 가지 매칭 결과를 한눈에 출력
                self.get_logger().info(f'[프레임 {self.frame_index}] 매칭 완료 -> 시간(이동 궤적): {temporal_match_count}개 | 공간(장애물 깊이): {stereo_match_count}개')

            # 6. IMU 사전 적분 및 비전-IMU 융합 그래프 최적화
            if self.last_image_time is not None:
                # --- 데이터 준비 ---
                imu_block = [(t, m) for t, m in self.imu_buffer if self.last_image_time < t <= corrected_camera_time]
                self.imu_buffer = [(t, m) for t, m in self.imu_buffer if t > corrected_camera_time]

                # --- 데이터 품질 검사 (Gating) ---
                MIN_INLIERS_FOR_UPDATE = 20 # VIO 업데이트를 위한 최소 PnP 인라이어 수
                if vision_rel_pose is None or inlier_count < MIN_INLIERS_FOR_UPDATE:
                    self.get_logger().warn(f'프레임 {self.frame_index}의 비전 품질 낮음 (Inliers: {inlier_count})! VIO 업데이트를 건너뜁니다.')
                    # 다음 프레임을 위해 상태는 업데이트하지만, IMU 적분기는 리셋하여 쓰레기값 누적 방지
                    self.last_image_time = corrected_camera_time
                    self.prev_left_data = curr_left_data
                    self.imu_preintegrator.resetIntegrationAndSetBias(self.current_bias)
                    return # 현재 콜백 함수를 여기서 종료
                
                if len(imu_block) == 0:
                    self.get_logger().warn('경고: 현재 프레임에 해당하는 IMU 데이터가 없습니다! VIO 업데이트를 건너뜁니다.')
                    # 다음 프레임을 위해 상태는 업데이트하지만, IMU 적분기는 리셋하여 쓰레기값 누적 방지
                    self.last_image_time = corrected_camera_time
                    self.prev_left_data = curr_left_data
                    self.imu_preintegrator.resetIntegrationAndSetBias(self.current_bias)
                    return # 현재 콜백 함수를 여기서 종료

                # --- VIO 업데이트 (Happy Path) ---
                if self.frame_index == 0:
                    prior_pose = self.current_pose 
                    prior_vel = self.current_velocity    
                    pose_noise = gtsam.noiseModel.Diagonal.Sigmas(np.ones(6) * 0.1)
                    vel_noise = gtsam.noiseModel.Isotropic.Sigma(3, 0.1)
                    # 초기 IMU 바이어스에 대한 불확실성을 높게 설정합니다. (매우 약한 Prior)
                    # 너무 강한 Prior는 실제 바이어스 값과 차이가 클 경우 최적화를 방해할 수 있습니다.
                    bias_noise = gtsam.noiseModel.Isotropic.Sigma(6, 0.5)

                    self.graph.add(gtsam.PriorFactorPose3(X(0), prior_pose, pose_noise))
                    self.graph.add(gtsam.PriorFactorVector(V(0), prior_vel, vel_noise))
                    self.graph.add(gtsam.PriorFactorConstantBias(B(0), self.current_bias, bias_noise))
                    
                    self.initial_values.insert(X(0), prior_pose)
                    self.initial_values.insert(V(0), prior_vel)
                    self.initial_values.insert(B(0), self.current_bias)

                last_t = self.last_image_time
                for t, msg in imu_block:
                    dt = (t - last_t) * 1e-9
                    # dt가 0보다 크고 0.5초(500ms) 미만일 때만 정상으로 간주
                    if 0 < dt < 0.5: 
                        # 예시: IMU의 축을 카메라 축(오른쪽 X, 아래쪽 Y, 앞쪽 Z)에 맞게 변환해야 함
                        # 이 부분은 oCamS 매뉴얼에 따라 x, y, z의 위치나 부호(-)를 조절하셔야 합니다.
                        acc = np.array([msg.linear_acceleration.y, msg.linear_acceleration.z, msg.linear_acceleration.x]) 
                        gyro = np.array([msg.angular_velocity.y, msg.angular_velocity.z, msg.angular_velocity.x])
                        self.imu_preintegrator.integrateMeasurement(acc, gyro, dt)
                    last_t = t
                
                # 마지막 IMU 데이터부터 현재 카메라 이미지까지의 빈틈(Gap) 적분
                dt_gap = (corrected_camera_time - last_t) * 1e-9
                # Gap 적분 부분도 동일하게 방어
                if 0 < dt_gap < 0.5 and len(imu_block) > 0:
                    _, last_msg = imu_block[-1]
                    acc = np.array([last_msg.linear_acceleration.y, last_msg.linear_acceleration.z, last_msg.linear_acceleration.x])
                    gyro = np.array([last_msg.angular_velocity.y, last_msg.angular_velocity.z, last_msg.angular_velocity.x])
                    self.imu_preintegrator.integrateMeasurement(acc, gyro, dt_gap)

                imu_factor = gtsam.ImuFactor(
                    X(self.frame_index), V(self.frame_index),
                    X(self.frame_index + 1), V(self.frame_index + 1),
                    B(self.frame_index), self.imu_preintegrator
                )
                self.graph.add(imu_factor)

                # IMU Bias의 Random Walk 모델링 (B(i)와 B(i+1) 연결)
                bias_rw_noise = gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)
                self.graph.add(gtsam.BetweenFactorConstantBias(
                    B(self.frame_index), B(self.frame_index + 1), gtsam.imuBias.ConstantBias(), bias_rw_noise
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

                # 그래프가 충분히 성숙해지기 전(최소 2-3 프레임)에는 완전한 추정을 피합니다.
                # 초기 프레임의 그래프는 희소하여 Indeterminant Linear System 에러를 유발할 수 있습니다.
                # 이 지연 시간을 늘려 초기 안정성을 더욱 확보합니다.
                if self.frame_index > 5:
                    # 최적화된 결과 가져오기
                    result = self.isam2.calculateEstimate()
                    
                    # 현재 상태 갱신
                    self.current_pose = result.atPose3(X(self.frame_index + 1))
                    self.current_velocity = result.atVector(V(self.frame_index + 1))
                    self.current_bias = result.atConstantBias(B(self.frame_index + 1))
                else:
                    # 초기 프레임에서는 IMU 예측값을 그대로 사용
                    self.current_pose = predicted_nav_state.pose()
                    self.current_velocity = predicted_nav_state.velocity()
                    # self.current_bias는 이전 값을 유지

                # 최신 Bias로 IMU 사전 적분기 초기화 (매 스텝마다 수행)
                self.imu_preintegrator.resetIntegrationAndSetBias(self.current_bias)
                
                # 다음 턴을 위해 비우기
                self.graph.resize(0)
                self.initial_values.clear()

                # --- 6-2. 3D 궤적(Odometry) RViz 시각화용 발행 ---
                odom_msg = Odometry()
                odom_msg.header.stamp = left_msg.header.stamp
                odom_msg.header.frame_id = 'world'  # 기준 좌표계
                odom_msg.child_frame_id = 'camera_frame'  # 움직이는 로봇(카메라) 좌표계
                
                odom_msg.pose.pose.position.x = float(self.current_pose.x())
                odom_msg.pose.pose.position.y = float(self.current_pose.y())
                odom_msg.pose.pose.position.z = float(self.current_pose.z())
                
                # 회전 행렬을 쿼터니언으로 변환 (scipy 사용, [x, y, z, w] 반환)
                R_mat = self.current_pose.rotation().matrix()

                # --- [추가된 안전장치] NaN 폭발 감지 ---
                if np.isnan(R_mat).any() or np.isinf(R_mat).any():
                    self.get_logger().error('🚨 치명적 오류: GTSAM 최적화 결과가 NaN으로 폭발했습니다! (시간 동기화 문제 의심)')
                    self.get_logger().error(f'카메라 시간: {corrected_camera_time}, IMU 시간: {self.last_image_time}')
                    
                    # 시스템이 죽지 않도록 그래프를 초기화하고 이번 프레임은 스킵합니다.
                    self.graph.resize(0)
                    self.initial_values.clear()
                    self.isam2 = gtsam.ISAM2(self.isam2_params)
                    self.frame_index = 0
                    self.last_image_time = None
                    self.prev_left_data = None
                    self.imu_preintegrator.resetIntegrationAndSetBias(self.current_bias)
                    return  # 콜백 종료
                # ------------------------------------

                q = R_scipy.from_matrix(R_mat).as_quat()
                odom_msg.pose.pose.orientation.x = float(q[0])
                odom_msg.pose.pose.orientation.y = float(q[1])
                odom_msg.pose.pose.orientation.z = float(q[2])
                odom_msg.pose.pose.orientation.w = float(q[3])
                
                self.odom_pub.publish(odom_msg)

                self.frame_index += 1
                self.get_logger().info(f'VIO 업데이트 성공! 다음 프레임 인덱스: {self.frame_index}')

            # 7. 데이터 및 타임스탬프 갱신하여 다음 턴 준비
            self.last_image_time = corrected_camera_time
            self.prev_left_data = curr_left_data

            # 8. RViz 시각화용 이미지 생성 (공간 매칭 결과를 시각화)
            # 최적화 3: 토픽을 수신하는 노드(RViz 등)가 있을 때만 CPU 집약적인 그리기 연산 수행
            if self.match_pub.get_subscription_count() > 0:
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
                    #cv2.line(out_img, (x0, y0), (x1, y1), (0, 255, 0), 1)

                match_msg = self.bridge.cv2_to_imgmsg(out_img, encoding='bgr8')
                match_msg.header = left_msg.header
                self.match_pub.publish(match_msg)

        except (Exception, RuntimeError) as e:
            import traceback
            self.get_logger().error(f'Error processing frames:\n{traceback.format_exc()}')
            # 에러 발생 시 상태 꼬임(key already exists) 방지를 위해 초기화
            self.graph.resize(0)
            self.initial_values.clear()
            
            # iSAM2 내부 상태가 오염되었을 수 있으므로 최적화기 완전 초기화 (VIO Reset)
            self.get_logger().warn('iSAM2 에러 복구 중... 최적화기를 초기화합니다.')
            self.isam2 = gtsam.ISAM2(self.isam2_params)
            self.frame_index = 0
            self.last_image_time = None
            self.prev_left_data = None
            self.imu_preintegrator.resetIntegrationAndSetBias(self.current_bias)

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
        rclpy.shutdown()

if __name__ == '__main__':
    main()
