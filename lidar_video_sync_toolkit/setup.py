from glob import glob
import os
from setuptools import setup

package_name = 'lidar_video_sync_toolkit'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Jinfeng Wang',
    maintainer_email='jinfeng.wang25@gmail.com',
    description=(
        'ROS 2 toolkit for synchronized Unitree B2 front-camera video and '
        'LiDAR recording, timestamp alignment, RViz/Open3D playback, and '
        'rosbag2 MCAP export.'
    ),
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'recorder_node_sdk2 = lidar_video_sync_toolkit.recorder_node_sdk2:main',
            'sync_and_export = lidar_video_sync_toolkit.sync_and_export:main',
            'visualizer = lidar_video_sync_toolkit.visualizer:main',
            'play_lidar_rviz = lidar_video_sync_toolkit.play_lidar_rviz:main',
            'bag_lidar_from_bins = lidar_video_sync_toolkit.bag_lidar_from_bins:main',
        ],
    },
)
