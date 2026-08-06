import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    dataset_dir_arg = DeclareLaunchArgument(
        'dataset_dir',
        default_value=os.path.expanduser('~/datasets/KITTI/odometry/dataset'),
        description=(
            'KITTI odometry dataset directory with sequences/ and poses/.'
        ),
    )
    sequence_arg = DeclareLaunchArgument(
        'sequence',
        default_value='00',
        description='KITTI odometry sequence id, for example 00, 01, ...',
    )
    rate_arg = DeclareLaunchArgument(
        'rate_hz',
        default_value='10.0',
        description='KITTI playback rate in Hz.',
    )
    start_index_arg = DeclareLaunchArgument(
        'start_index',
        default_value='0',
        description='First KITTI frame index to publish.',
    )
    end_index_arg = DeclareLaunchArgument(
        'end_index',
        default_value='-1',
        description=(
            'Last KITTI frame index to publish; -1 means end of sequence.'
        ),
    )
    loop_arg = DeclareLaunchArgument(
        'loop',
        default_value='false',
        description='Loop KITTI sequence playback.',
    )
    metrics_csv_path_arg = DeclareLaunchArgument(
        'metrics_csv_path',
        default_value='',
        description='Metrics CSV output path. Empty uses the node default.',
    )
    launch_rviz_arg = DeclareLaunchArgument(
        'launch_rviz',
        default_value='true',
        description='Start RViz2 with the stereo VO comparison layout.',
    )
    publish_orbslam3_arg = DeclareLaunchArgument(
        'publish_orbslam3',
        default_value='true',
        description='Publish a saved ORB-SLAM3 KITTI trajectory for RViz comparison.',
    )
    orbslam3_trajectory_path_arg = DeclareLaunchArgument(
        'orbslam3_trajectory_path',
        default_value=os.path.expanduser(
            '~/ros2_ws/results/orbslam3_kitti_seq00/CameraTrajectory_seq00.txt'
        ),
        description='KITTI-format ORB-SLAM3 trajectory file.',
    )

    config_file = os.path.join(
        get_package_share_directory('superpoint_slam'),
        'config',
        'stereo_vo_comparison_params.yaml',
    )

    kitti_publisher = Node(
        package='superpoint_slam',
        executable='kitti_stereo_publisher',
        name='kitti_stereo_publisher',
        output='screen',
        parameters=[{
            'dataset_dir': ParameterValue(
                LaunchConfiguration('dataset_dir'),
                value_type=str,
            ),
            'sequence': ParameterValue(
                LaunchConfiguration('sequence'),
                value_type=str,
            ),
            'rate_hz': ParameterValue(
                LaunchConfiguration('rate_hz'),
                value_type=float,
            ),
            'start_index': ParameterValue(
                LaunchConfiguration('start_index'),
                value_type=int,
            ),
            'end_index': ParameterValue(
                LaunchConfiguration('end_index'),
                value_type=int,
            ),
            'loop': ParameterValue(
                LaunchConfiguration('loop'),
                value_type=bool,
            ),
            'frames.world': 'world',
        }],
    )

    comparison_node = Node(
        package='superpoint_slam',
        executable='stereo_vo_comparison',
        name='stereo_vo_comparison',
        output='screen',
        parameters=[
            config_file,
            {
                'camera.use_camera_info': True,
                'processing.image_width': 0,
                'processing.image_height': 0,
                'output.world_frame_id': 'world',
                'output.convert_optical_to_ros': True,
                'vo.max_translation_per_frame_m': 5.0,
                'vo.max_rotation_per_frame_deg': 15.0,
                'metrics.csv_path': ParameterValue(
                    LaunchConfiguration('metrics_csv_path'),
                    value_type=str,
                ),
            },
        ],
    )

    orbslam3_trajectory_node = Node(
        package='superpoint_slam',
        executable='kitti_trajectory_publisher',
        name='orbslam3_trajectory_publisher',
        output='screen',
        condition=IfCondition(LaunchConfiguration('publish_orbslam3')),
        parameters=[{
            'trajectory_path': ParameterValue(
                LaunchConfiguration('orbslam3_trajectory_path'),
                value_type=str,
            ),
            'topics.path': '/orbslam3/trajectory',
            'topics.odometry': '/orbslam3/odometry',
            'frames.world': 'world',
            'frames.child': 'orbslam3_camera',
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
        dataset_dir_arg,
        sequence_arg,
        rate_arg,
        start_index_arg,
        end_index_arg,
        loop_arg,
        metrics_csv_path_arg,
        launch_rviz_arg,
        publish_orbslam3_arg,
        orbslam3_trajectory_path_arg,
        kitti_publisher,
        comparison_node,
        orbslam3_trajectory_node,
        rviz_node,
    ])
