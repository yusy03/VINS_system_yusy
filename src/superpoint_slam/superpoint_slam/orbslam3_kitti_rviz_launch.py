import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    orbslam3_trajectory_path_arg = DeclareLaunchArgument(
        'orbslam3_trajectory_path',
        default_value=os.path.expanduser(
            '~/ros2_ws/results/orbslam3_kitti_seq00/CameraTrajectory_seq00.txt'
        ),
        description='KITTI-format ORB-SLAM3 trajectory file.',
    )
    ground_truth_path_arg = DeclareLaunchArgument(
        'ground_truth_path',
        default_value=os.path.expanduser(
            '~/datasets/KITTI/odometry/dataset/poses/00.txt'
        ),
        description='KITTI odometry ground truth pose file.',
    )
    launch_rviz_arg = DeclareLaunchArgument(
        'launch_rviz',
        default_value='true',
        description='Start RViz2 with the stereo VO comparison layout.',
    )

    orbslam3_trajectory_node = Node(
        package='superpoint_slam',
        executable='kitti_trajectory_publisher',
        name='orbslam3_trajectory_publisher',
        output='screen',
        parameters=[{
            'trajectory_path': ParameterValue(
                LaunchConfiguration('orbslam3_trajectory_path'),
                value_type=str,
            ),
            'topics.path': '/orbslam3/trajectory',
            'topics.odometry': '/orbslam3/odometry',
            'frames.world': 'world',
            'frames.child': 'orbslam3_camera',
            'publish_tf': True,
            'convert_optical_to_ros': True,
        }],
    )

    ground_truth_node = Node(
        package='superpoint_slam',
        executable='kitti_trajectory_publisher',
        name='kitti_ground_truth_trajectory_publisher',
        output='screen',
        parameters=[{
            'trajectory_path': ParameterValue(
                LaunchConfiguration('ground_truth_path'),
                value_type=str,
            ),
            'topics.path': '/kitti/ground_truth_path',
            'topics.odometry': '/kitti/ground_truth_odom',
            'frames.world': 'world',
            'frames.child': 'kitti_gt_camera',
            'publish_tf': False,
            'convert_optical_to_ros': True,
        }],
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
        orbslam3_trajectory_path_arg,
        ground_truth_path_arg,
        launch_rviz_arg,
        orbslam3_trajectory_node,
        ground_truth_node,
        rviz_node,
    ])
