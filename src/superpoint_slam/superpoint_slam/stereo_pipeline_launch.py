import os
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    imu_port_arg = DeclareLaunchArgument(
        'imu_port',
        default_value='/dev/ttyACM0',
        description='Serial device used by the oCamS IMU.'
    )
    imu_port = LaunchConfiguration('imu_port')

    # 1. oCam-S 카메라 드라이버 노드 설정
    # 기존 수동 실행과 동일:
    # ros2 run v4l2_camera v4l2_camera_node --ros-args
    #   -p video_device:=/dev/video0 -p image_size:=[1280,720]
    #   -p pixel_format:=YUYV -p output_encoding:=yuv422_yuy2
    camera_node = Node(
        package='v4l2_camera',
        executable='v4l2_camera_node',
        name='v4l2_camera_node',
        output='screen',
        parameters=[{
            'video_device': '/dev/video0',
            'image_size': [1280, 720],
            'pixel_format': 'YUYV',
            'output_encoding': 'yuv422_yuy2',
        }]
    )

    # 2. oCam-S 스테레오 이미지 분리 노드 설정
    ocams_split_node = Node(
        package='ocams_ros2',
        executable='ocams_bayer_split_node',
        name='ocams_bayer_split_node',
        output='screen',
        parameters=[{
            'publish_raw_images': True,
            'rect_width': 640,
            'rect_height': 480,
        }],
    )

    # 3. oCam-S IMU 드라이버 노드 설정
    ocams_imu_node = Node(
        package='ocams_ros2',
        executable='ocams_imu_node', 
        name='ocams_imu_node',
        output='screen',
        parameters=[{
            'port': imu_port,
            'baudrate': 115200,
            'imu_rate': 100.0,
        }]
    )

    # 4. oCam-S 카메라-IMU 간의 정적 변환(Static TF)을 발행하는 노드
    # 이 노드는 카메라 좌표계(camera_frame)와 IMU 좌표계(camera_imu_frame)의
    # 물리적 관계를 ROS 네트워크에 알려줍니다. VIO/SLAM에서 매우 중요합니다.
    ocams_static_tf_node = Node(
        package='ocams_ros2',
        executable='ocams_static_tf_node',
        name='ocams_static_tf_node',
        output='screen',
        parameters=[{
            # 이 값들은 실제 카메라와 IMU의 장착 위치/방향에 따라 정밀하게 측정/수정해야 합니다.
            'x': 0.0, 'y': 0.0, 'z': 0.0,       # 예: IMU가 카메라보다 1cm 앞에 있다면 z: 0.01
            # vins_ocams_stereo_imu.yaml의 body_T_cam0 회전과 같은 camera -> IMU 방향입니다.
            'roll': 1.57079632679,
            'pitch': -1.57079632679,
            'yaw': 0.0,
        }]
    )

    # 5. YAML 설정 파일의 절대 경로 가져오기
    config_file = os.path.join(
        get_package_share_directory('superpoint_slam'),
        'config',
        'vins_ocams_stereo_imu.yaml'
    )

    # 6. SLAM 파이프라인 노드 설정
    stereo_pipeline_node = Node(
        package='superpoint_slam',
        executable='stereo_tensor_pipeline', 
        name='stereo_tensor_pipeline',
        parameters=[config_file],
        output='screen'
    )

    return LaunchDescription([
        imu_port_arg,
        camera_node,
        ocams_split_node,
        ocams_imu_node,
        ocams_static_tf_node,
        stereo_pipeline_node
    ])
