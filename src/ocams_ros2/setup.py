import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'ocams_ros2'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yusy',
    maintainer_email='yusy@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
	    'console_scripts': [
		'ocams_node = ocams_ros2.ocams_node:main',
		'yuv_test_node = ocams_ros2.yuv_test_node:main',
		'ocams_bayer_split_node = ocams_ros2.ocams_bayer_split_node:main',
		'ocams_imu_node = ocams_ros2.ocams_imu_node:main',
		'ocams_static_tf_node = ocams_ros2.ocams_static_tf_node:main',
	    ],
    },
)
