import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    sequence_path = DeclareLaunchArgument(
        'sequence_path',
        default_value=os.path.expanduser('~/datasets/EuRoC/machine_hall/MH_01_easy'),
    )
    config_path = DeclareLaunchArgument(
        'config_path',
        default_value=os.path.expanduser(
            '~/ros2_ws/src/VINS-Fusion-ROS2/config/euroc/euroc_stereo_ros2_ws.yaml'
        ),
    )
    rate_hz = DeclareLaunchArgument('rate_hz', default_value='20.0')
    start_delay = DeclareLaunchArgument('start_delay_sec', default_value='8.0')

    vins_node = Node(
        package='vins',
        executable='vins_node',
        name='vins_estimator',
        output='screen',
        arguments=[LaunchConfiguration('config_path')],
    )
    publisher = Node(
        package='superpoint_slam',
        executable='euroc_raw_publisher',
        name='euroc_raw_publisher',
        output='screen',
        parameters=[{
            'sequence_path': ParameterValue(LaunchConfiguration('sequence_path'), value_type=str),
            'rate_hz': ParameterValue(LaunchConfiguration('rate_hz'), value_type=float),
            'start_delay_sec': ParameterValue(LaunchConfiguration('start_delay_sec'), value_type=float),
        }],
    )
    shutdown_when_replay_finishes = RegisterEventHandler(
        OnProcessExit(
            target_action=publisher,
            on_exit=[EmitEvent(event=Shutdown(reason='EuRoC replay finished'))],
        )
    )
    return LaunchDescription([
        sequence_path,
        config_path,
        rate_hz,
        start_delay,
        vins_node,
        publisher,
        shutdown_when_replay_finishes,
    ])
