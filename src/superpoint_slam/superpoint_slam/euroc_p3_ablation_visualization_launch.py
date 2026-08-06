import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument('converted_gt'),
        DeclareLaunchArgument('converted_times'),
        DeclareLaunchArgument('camera_csv'),
        DeclareLaunchArgument('b1_csv'),
        DeclareLaunchArgument('result_root'),
        DeclareLaunchArgument('end_index', default_value='-1'),
    ]
    publisher = Node(
        package='superpoint_slam',
        executable='euroc_p3_ablation_visualization',
        output='screen',
        parameters=[{
            'files.gt': ParameterValue(LaunchConfiguration('converted_gt'), value_type=str),
            'files.times': ParameterValue(LaunchConfiguration('converted_times'), value_type=str),
            'files.camera_csv': ParameterValue(LaunchConfiguration('camera_csv'), value_type=str),
            'files.b1': ParameterValue(LaunchConfiguration('b1_csv'), value_type=str),
            'files.result_root': ParameterValue(LaunchConfiguration('result_root'), value_type=str),
            'comparison.end_index': ParameterValue(LaunchConfiguration('end_index'), value_type=int),
        }],
    )
    rviz = Node(
        package='rviz2', executable='rviz2', output='screen',
        arguments=['-d', os.path.join(
            get_package_share_directory('superpoint_slam'),
            'rviz', 'euroc_p3_ablation.rviz',
        )],
    )
    return LaunchDescription(args + [publisher, rviz])
