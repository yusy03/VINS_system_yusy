import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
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
            'publish_raw_images': False,
            'rect_width': 640,
            'rect_height': 480,
        }],
    )

    # 3. YAML 설정 파일의 절대 경로 가져오기
    config_file = os.path.join(
        get_package_share_directory('superpoint_slam'),
        'config',
        'stereo_only_params.yaml'
    )

    # 4. SLAM 파이프라인 노드 설정
    stereo_pipeline_node = Node(
        package='superpoint_slam',
        executable='stereo_tensor_pipeline', 
        name='stereo_tensor_pipeline',
        parameters=[config_file],
        output='screen'
    )

    return LaunchDescription([
        camera_node,
        ocams_split_node,
        stereo_pipeline_node
    ])
