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
        (os.path.join('share', package_name, 'launch'), glob('superpoint_slam/*_launch.py')),
        (os.path.join('share', package_name, 'config'), glob('superpoint_slam/*.yaml')),
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*.sh')),
        (os.path.join('share', package_name, 'docs'), glob('docs/*.md')),
        (os.path.join('share', package_name, 'docker', 'kalibr'), glob('docker/kalibr/*')),
    ],
    package_data={
        'superpoint_slam': ['models/weights/*.pth'],
    },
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
        	'stereo_tensor_pipeline = superpoint_slam.stereo_tensor_pipeline:main',
        ],
    },
)
