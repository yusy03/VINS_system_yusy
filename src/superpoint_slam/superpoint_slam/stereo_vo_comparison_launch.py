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
    launch_rviz_arg = DeclareLaunchArgument(
        'launch_rviz',
        default_value='true',
        description='Start RViz2 with the stereo VO comparison layout.',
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
        }],
    )

    ocams_split_node = Node(
        package='ocams_ros2',
        executable='ocams_bayer_split_node',
        name='ocams_bayer_split_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('launch_split')),
        parameters=[{
            'publish_raw_images': True,
            'rect_width': 640,
            'rect_height': 480,
        }],
    )

    config_file = os.path.join(
        get_package_share_directory('superpoint_slam'),
        'config',
        'stereo_vo_comparison_params.yaml',
    )

    comparison_node = Node(
        package='superpoint_slam',
        executable='stereo_vo_comparison',
        name='stereo_vo_comparison',
        parameters=[config_file],
        output='screen',
    )

    rviz_config = os.path.join(
        get_package_share_directory('superpoint_slam'),
        'rviz',
        'superpoint_slam.rviz',
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        condition=IfCondition(LaunchConfiguration('launch_rviz')),
        arguments=['-d', rviz_config],
    )

    return LaunchDescription([
        launch_camera_arg,
        launch_split_arg,
        video_device_arg,
        launch_rviz_arg,
        camera_node,
        ocams_split_node,
        comparison_node,
        rviz_node,
    ])
