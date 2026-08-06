import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument(
            'deep_csv',
            default_value=os.path.expanduser(
                '~/ros2_ws/results/deep_vo_euroc/mh01_pgo_smooth20_v2.csv'
            ),
        ),
        DeclareLaunchArgument(
            'ablation_frontend_only_csv',
            default_value=os.path.expanduser(
                '~/ros2_ws/results/deep_vo_euroc/mh01_ablation_frontend_only.csv'
            ),
        ),
        DeclareLaunchArgument(
            'ablation_motion_ba_csv',
            default_value=os.path.expanduser(
                '~/ros2_ws/results/deep_vo_euroc/mh01_ablation_motion_ba.csv'
            ),
        ),
        DeclareLaunchArgument(
            'ablation_sliding_window_ba_csv',
            default_value=os.path.expanduser(
                '~/ros2_ws/results/deep_vo_euroc/mh01_ablation_sliding_window_ba.csv'
            ),
        ),
        DeclareLaunchArgument(
            'ablation_full_backend_csv',
            default_value=os.path.expanduser(
                '~/ros2_ws/results/deep_vo_euroc/mh01_ablation_full_backend.csv'
            ),
        ),
        DeclareLaunchArgument(
            'vins_csv',
            default_value=os.path.expanduser('~/ros2_ws/results/vins_fusion_euroc_mh01/vio.csv'),
        ),
        DeclareLaunchArgument('baseline_vins_csv', default_value=''),
        DeclareLaunchArgument('vins_timestamp_anchor_csv', default_value=''),
        DeclareLaunchArgument(
            'converted_gt',
            default_value=os.path.expanduser('~/ros2_ws/results/euroc_kitti_like/poses/00.txt'),
        ),
        DeclareLaunchArgument(
            'converted_times',
            default_value=os.path.expanduser(
                '~/ros2_ws/results/euroc_kitti_like/sequences/00/times.txt'
            ),
        ),
        DeclareLaunchArgument(
            'euroc_camera_csv',
            default_value=os.path.expanduser(
                '~/datasets/EuRoC/machine_hall/MH_01_easy/mav0/cam0/data.csv'
            ),
        ),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        DeclareLaunchArgument('show_images', default_value='false'),
        DeclareLaunchArgument('image_sequence_path', default_value=''),
        DeclareLaunchArgument('image_rate_hz', default_value='15.0'),
        DeclareLaunchArgument(
            'rviz_config',
            default_value=os.path.join(
                get_package_share_directory('superpoint_slam'),
                'rviz',
                'euroc_trajectory_comparison.rviz',
            ),
        ),
        DeclareLaunchArgument('vins_relative_to_first', default_value='false'),
        DeclareLaunchArgument('include_ablations', default_value='true'),
        DeclareLaunchArgument('truncate_gt_to_common_support', default_value='false'),
    ]
    comparison = Node(
        package='superpoint_slam',
        executable='euroc_trajectory_comparison',
        name='euroc_trajectory_comparison',
        output='screen',
        parameters=[{
            'files.deep_csv': ParameterValue(LaunchConfiguration('deep_csv'), value_type=str),
            'files.ablation_frontend_only_csv': ParameterValue(
                LaunchConfiguration('ablation_frontend_only_csv'), value_type=str
            ),
            'files.ablation_motion_ba_csv': ParameterValue(
                LaunchConfiguration('ablation_motion_ba_csv'), value_type=str
            ),
            'files.ablation_sliding_window_ba_csv': ParameterValue(
                LaunchConfiguration('ablation_sliding_window_ba_csv'), value_type=str
            ),
            'files.ablation_full_backend_csv': ParameterValue(
                LaunchConfiguration('ablation_full_backend_csv'), value_type=str
            ),
            'files.vins_csv': ParameterValue(LaunchConfiguration('vins_csv'), value_type=str),
            'files.baseline_vins_csv': ParameterValue(
                LaunchConfiguration('baseline_vins_csv'), value_type=str
            ),
            'files.vins_timestamp_anchor_csv': ParameterValue(
                LaunchConfiguration('vins_timestamp_anchor_csv'), value_type=str
            ),
            'files.converted_gt': ParameterValue(LaunchConfiguration('converted_gt'), value_type=str),
            'files.converted_times': ParameterValue(
                LaunchConfiguration('converted_times'), value_type=str
            ),
            'files.euroc_camera_csv': ParameterValue(
                LaunchConfiguration('euroc_camera_csv'), value_type=str
            ),
            'files.vins_relative_to_first': ParameterValue(
                LaunchConfiguration('vins_relative_to_first'), value_type=bool
            ),
            'visualization.include_ablations': ParameterValue(
                LaunchConfiguration('include_ablations'), value_type=bool
            ),
            'visualization.truncate_gt_to_common_support': ParameterValue(
                LaunchConfiguration('truncate_gt_to_common_support'), value_type=bool
            ),
        }],
    )
    image_publisher = Node(
        package='superpoint_slam',
        executable='kitti_stereo_publisher',
        name='demo_image_publisher',
        output='screen',
        condition=IfCondition(LaunchConfiguration('show_images')),
        parameters=[{
            'sequence_path': ParameterValue(
                LaunchConfiguration('image_sequence_path'), value_type=str
            ),
            'rate_hz': ParameterValue(LaunchConfiguration('image_rate_hz'), value_type=float),
            'start_delay_sec': 0.5,
            'loop': True,
            'publish_ground_truth': False,
            'topics.left_image': '/left/image_rect',
            'topics.right_image': '/right/image_rect',
        }],
    )
    keypoint_overlay = Node(
        package='superpoint_slam',
        executable='superpoint_keypoint_overlay',
        name='demo_keypoint_overlay',
        output='screen',
        condition=IfCondition(LaunchConfiguration('show_images')),
        parameters=[{
            'input_topic': '/left/image_rect',
            'right_input_topic': '/right/image_rect',
            'output_topic': '/vo_compare/deep/keypoints',
            'max_keypoints': 384,
            'publish_every_n': 2,
        }],
    )
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        condition=IfCondition(LaunchConfiguration('launch_rviz')),
        arguments=[
            '-d',
            LaunchConfiguration('rviz_config'),
        ],
    )
    return LaunchDescription(args + [comparison, image_publisher, keypoint_overlay, rviz])
