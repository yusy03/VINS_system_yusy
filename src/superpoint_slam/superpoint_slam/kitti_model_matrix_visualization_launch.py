import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    home = os.path.expanduser('~')
    workspace = os.path.join(home, 'ros2_ws')
    node = Node(
        package='superpoint_slam',
        executable='kitti_model_matrix_visualization',
        output='screen',
        parameters=[{
            'comparison.end_index': 2700,
            'files.gt': os.path.join(home, 'datasets/KITTI/odometry/dataset/poses/00.txt'),
            'files.b1': os.path.join(workspace, 'results/vins_fusion_ros2_kitti_seq00/vio.txt'),
            'files.b2': os.path.join(workspace, 'results/kitti_model_matrix/B2_superpoint_lightglue_pnp.csv'),
            'files.p1': os.path.join(workspace, 'results/kitti_model_matrix/P1_sliding_window_ba.csv'),
            'files.p2': os.path.join(workspace, 'results/kitti_model_matrix/P2_loop_pgo.csv'),
            'files.p3': os.path.join(workspace, 'results/kitti_p3_ablation/P3-A4_vio.csv'),
            'files.p3_anchor': os.path.join(workspace, 'results/kitti_p3_ablation/P3-A4_anchor.csv'),
        }],
    )
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(
            get_package_share_directory('superpoint_slam'),
            'rviz',
            'kitti_p3_ablation.rviz',
        )],
        output='screen',
    )
    image_publisher = Node(
        package='superpoint_slam',
        executable='kitti_stereo_publisher',
        name='demo_image_publisher',
        output='screen',
        parameters=[{
            'sequence_path': os.path.join(
                home, 'datasets/KITTI/odometry/dataset/sequences/00'
            ),
            'poses_file': os.path.join(home, 'datasets/KITTI/odometry/dataset/poses/00.txt'),
            'start_index': 0,
            'end_index': 2700,
            'rate_hz': 15.0,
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
        parameters=[{
            'input_topic': '/left/image_rect',
            'right_input_topic': '/right/image_rect',
            'output_topic': '/vo_compare/deep/keypoints',
            'max_keypoints': 384,
            'publish_every_n': 2,
        }],
    )
    return LaunchDescription([node, image_publisher, keypoint_overlay, rviz])
