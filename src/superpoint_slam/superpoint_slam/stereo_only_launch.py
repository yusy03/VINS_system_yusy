import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    launch_camera_arg = DeclareLaunchArgument(
        'launch_camera',
        default_value='false',
        description='Start v4l2_camera_node from this launch file.',
    )
    launch_split_arg = DeclareLaunchArgument(
        'launch_split',
        default_value='false',
        description='Start ocams_bayer_split_node from this launch file.',
    )
    video_device_arg = DeclareLaunchArgument(
        'video_device',
        default_value='/dev/video0',
        description='Video device used when launch_camera is true.',
    )

    camera_node = Node(
        package='v4l2_camera',
        executable='v4l2_camera_node',
        name='v4l2_camera_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('launch_camera')),
        parameters=[{
            'video_device': LaunchConfiguration('video_device'),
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
        condition=IfCondition(LaunchConfiguration('launch_split')),
        parameters=[{
            'publish_raw_images': False,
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
        launch_camera_arg,
        launch_split_arg,
        video_device_arg,
        camera_node,
        ocams_split_node,
        stereo_pipeline_node,
    ])
