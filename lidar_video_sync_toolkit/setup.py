from setuptools import setup
import os
from glob import glob

package_name = 'lidar_video_sync_toolkit'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools', 'mcap'],
    zip_safe=True,
    maintainer='jiachenli',
    maintainer_email='jiachenli@todo.todo',
    description='Records lidar and video data from rslidar_points and front_videohub topics',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'recorder_node_sdk2 = lidar_video_sync_toolkit.recorder_node_sdk2:main',
            'visualizer = lidar_video_sync_toolkit.visualizer:main',
            'play_lidar_rviz = lidar_video_sync_toolkit.play_lidar_rviz:main',
            'bag_lidar_from_bins = lidar_video_sync_toolkit.bag_lidar_from_bins:main',
        ],
    },
)
