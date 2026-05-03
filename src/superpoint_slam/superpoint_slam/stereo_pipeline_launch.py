import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # YAML 설정 파일의 절대 경로를 가져옵니다.
    config_file = os.path.join(
        get_package_share_directory('superpoint_slam'),
        'config',
        'stereo_params.yaml'
    )

    # 파이프라인 노드를 실행하면서 파라미터를 주입합니다.
    stereo_pipeline_node = Node(
        package='superpoint_slam',
        executable='stereo_tensor_pipeline',  # setup.py의 entry_points에 지정된 실행 파일명
        name='stereo_tensor_pipeline',
        parameters=[config_file],
        output='screen'
    )

    return LaunchDescription([
        stereo_pipeline_node
    ])