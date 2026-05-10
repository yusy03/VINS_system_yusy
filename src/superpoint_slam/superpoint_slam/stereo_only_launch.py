import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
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

    config_file = os.path.join(
        get_package_share_directory('superpoint_slam'),
        'config',
        'stereo_only_params.yaml'
    )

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
        stereo_pipeline_node,
    ])
