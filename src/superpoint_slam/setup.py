import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'superpoint_slam'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (
            os.path.join('share', package_name, 'launch'),
            glob('superpoint_slam/*_launch.py')
        ),
        (
            os.path.join('share', package_name, 'config'),
            glob('superpoint_slam/*.yaml')
        ),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*.sh') + glob('scripts/*.py')),
        (os.path.join('share', package_name, 'docs'), glob('docs/*.md')),
    ],
    package_data={
        'superpoint_slam': ['models/weights/*.pth'],
    },
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yusy',
    maintainer_email='yusy@todo.todo',
    description='Stereo VO comparison for deep feature matching and ORB-SLAM3',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'stereo_tensor_pipeline = '
            'superpoint_slam.stereo_tensor_pipeline:main',
            'stereo_vo_comparison = '
            'superpoint_slam.stereo_vo_comparison_node:main',
            'kitti_stereo_publisher = '
            'superpoint_slam.kitti_stereo_publisher_node:main',
            'euroc_raw_publisher = '
            'superpoint_slam.euroc_raw_publisher_node:main',
            'euroc_trajectory_comparison = '
            'superpoint_slam.euroc_trajectory_comparison_node:main',
            'kitti_model_matrix_visualization = '
            'superpoint_slam.kitti_model_matrix_visualization_node:main',
            'kitti_trajectory_publisher = '
            'superpoint_slam.kitti_trajectory_publisher_node:main',
            'trajectory_metrics = '
            'superpoint_slam.trajectory_metrics_node:main',
            'path_alignment = '
            'superpoint_slam.path_alignment_node:main',
            'experiment_console = '
            'superpoint_slam.experiment_console:main',
            'euroc_p3_ablation_visualization = '
            'superpoint_slam.euroc_p3_ablation_visualization_node:main',
            'superpoint_keypoint_overlay = '
            'superpoint_slam.superpoint_keypoint_overlay_node:main',
        ],
    },
)
