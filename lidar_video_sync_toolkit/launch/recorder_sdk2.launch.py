from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    return LaunchDescription([
        # Suppress rcutils error messages
        SetEnvironmentVariable('RCUTILS_CONSOLE_OUTPUT_FORMAT', '[{severity}] [{name}]: {message}'),
        SetEnvironmentVariable('RCUTILS_LOGGING_BUFFERED_STREAM', '1'),
        
        DeclareLaunchArgument(
            'output_base_dir',
            default_value='/home/jiachenli/Videos',
            description='Base directory for recordings (timestamped folders created inside)'
        ),
        DeclareLaunchArgument(
            'lidar_topic',
            default_value='/rslidar_points',
            description='Lidar point cloud topic'
        ),
        DeclareLaunchArgument(
            'video_fps',
            default_value='21',
            description='Video capture frame rate'
        ),
        DeclareLaunchArgument(
            'network_interface',
            default_value='',
            description='Network interface for Unitree SDK2 (empty = auto)'
        ),
        
        Node(
            package='lidar_video_sync_toolkit',
            executable='recorder_node_sdk2',
            name='lidar_video_sync_toolkit',
            output='screen',
            parameters=[{
                'output_base_dir': LaunchConfiguration('output_base_dir'),
                'lidar_topic': LaunchConfiguration('lidar_topic'),
                'video_fps': LaunchConfiguration('video_fps'),
                'network_interface': LaunchConfiguration('network_interface'),
            }]
        )
    ])
