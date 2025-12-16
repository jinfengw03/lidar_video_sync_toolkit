#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import numpy as np
import os
import time
from datetime import datetime
import struct
import cv2
import threading
import csv

# Import Unitree SDK2 Python
try:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.b2.front_video.front_video_client import FrontVideoClient
except ImportError:
    print("ERROR: unitree_sdk2py not found!")
    print("Please install: pip3 install unitree_sdk2py")
    exit(1)


class LidarVideoRecorderSDK2(Node):
    def __init__(self):
        super().__init__('lidar_video_sync_toolkit_sdk2')
        # Parameters
        self.declare_parameter('output_base_dir', '/home/jiachenli/Videos')
        self.declare_parameter('lidar_topic', '/rslidar_points')
        self.declare_parameter('video_fps', 10)
        self.declare_parameter('network_interface', '')  # Empty = auto
        
        # No recording duration limit - user will stop manually
        output_base_dir = self.get_parameter('output_base_dir').value
        self.lidar_topic = self.get_parameter('lidar_topic').value
        self.video_fps = self.get_parameter('video_fps').value
        network_interface = self.get_parameter('network_interface').value
        
        # Create session-specific directory with timestamp
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = os.path.join(output_base_dir, self.session_id)
        
        self.lidar_count = 0
        self.video_count = 0
        self.start_time = None
        self.recording = False
        self.video_fps_log_period = 5.0
        self.video_last_log_time = None
        self.video_last_log_count = 0
        
        # Video writer
        self.video_writer = None
        self.video_filename = None
        self.video_thread = None
        self.video_thread_running = False
        
        # Create output directory structure
        self.lidar_dir = os.path.join(self.output_dir, 'lidar')
        self.video_dir = os.path.join(self.output_dir, 'video')
        os.makedirs(self.lidar_dir, exist_ok=True)
        os.makedirs(self.video_dir, exist_ok=True)

        # Timestamp logging for sync (video and lidar)
        self.video_ts_path = os.path.join(self.video_dir, 'video_timestamps.csv')
        self.lidar_ts_path = os.path.join(self.lidar_dir, 'lidar_timestamps.csv')
        self.video_ts_file = open(self.video_ts_path, 'w', newline='')
        self.lidar_ts_file = open(self.lidar_ts_path, 'w', newline='')
        self.video_ts_writer = csv.writer(self.video_ts_file)
        self.lidar_ts_writer = csv.writer(self.lidar_ts_file)
        self.video_ts_writer.writerow(['frame_idx', 'sec', 'nanosec'])
        self.lidar_ts_writer.writerow(['frame_idx', 'sec', 'nanosec'])
        self.video_ts_lock = threading.Lock()
        self.lidar_ts_lock = threading.Lock()
        
        # Initialize Unitree SDK2
        if network_interface:
            ChannelFactoryInitialize(0, network_interface)
            self.get_logger().info(f'Initialized Unitree SDK2 with interface: {network_interface}')
        else:
            ChannelFactoryInitialize(0)
            self.get_logger().info('Initialized Unitree SDK2 with default interface')
        
        # Create front camera client
        self.front_client = FrontVideoClient()
        self.front_client.SetTimeout(3.0)
        self.front_client.Init()
        self.get_logger().info('Front camera client initialized')
        
        # Subscriber to the rslidar_points topic
        self.lidar_subscription = self.create_subscription(
            PointCloud2,
            self.lidar_topic,
            self.lidar_callback,
            10
        )
        
        self.get_logger().info(f'Lidar Video Recorder SDK2 node started.')
        self.get_logger().info(f'Session ID: {self.session_id}')
        self.get_logger().info(f'Output directory: {self.output_dir}')
        self.get_logger().info(f'Lidar topic: {self.lidar_topic}')
        self.get_logger().info(f'Video FPS: {self.video_fps}')
        self.get_logger().info('Recording will continue until you stop it (Ctrl+C)')
        self.get_logger().info('Waiting for messages...')
        
        # No duration timer - user stops manually with Ctrl+C

    def cleanup(self):
        """Stop video thread and release video writer"""
        self.video_thread_running = False
        if self.video_thread is not None:
            self.video_thread.join(timeout=5.0)
        
        if self.video_writer is not None:
            self.video_writer.release()
            self.get_logger().info(f'Video saved to: {self.video_filename}')
        if self.video_ts_file is not None:
            self.video_ts_file.close()
        if self.lidar_ts_file is not None:
            self.lidar_ts_file.close()
    
    def video_capture_thread(self):
        """Thread that continuously captures video frames from SDK2"""
        frame_interval = 1.0 / self.video_fps
        
        while self.video_thread_running:
            try:
                # Get image from front camera
                code, data = self.front_client.GetImageSample()
                
                if code != 0:
                    self.get_logger().warn(f'Failed to get video frame. Code: {code}')
                    time.sleep(frame_interval)
                    continue
                
                # Decode JPEG data
                img_array = np.frombuffer(bytes(data), dtype=np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                
                if frame is None:
                    self.get_logger().warn('Failed to decode video frame')
                    time.sleep(frame_interval)
                    continue
                
                # Initialize video writer if not exists
                if self.video_writer is None:
                    height, width = frame.shape[:2]
                    self.video_filename = os.path.join(
                        self.video_dir,
                        'front.mp4'
                    )
                    # Prefer H.264 (avc1) for broad compatibility (e.g., Google Drive)
                    fourcc = cv2.VideoWriter_fourcc(*'avc1')
                    self.video_writer = cv2.VideoWriter(
                        self.video_filename,
                        fourcc,
                        float(self.video_fps),
                        (width, height)
                    )
                    if not self.video_writer.isOpened():
                        self.get_logger().warn('H.264 (avc1) not available, falling back to mp4v')
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        self.video_writer = cv2.VideoWriter(
                            self.video_filename,
                            fourcc,
                            float(self.video_fps),
                            (width, height)
                        )
                    self.get_logger().info(
                        f'Created video file: {self.video_filename} '
                        f'({width}x{height}@{self.video_fps}fps)'
                    )
                
                # Write frame
                self.video_writer.write(frame)
                t_msg = self.get_clock().now().to_msg()
                with self.video_ts_lock:
                    self.video_ts_writer.writerow([self.video_count, t_msg.sec, t_msg.nanosec])
                    self.video_ts_file.flush()
                self.video_count += 1

                now = time.time()
                if self.video_last_log_time is None:
                    self.video_last_log_time = now
                    self.video_last_log_count = self.video_count
                elif now - self.video_last_log_time >= self.video_fps_log_period:
                    frames = self.video_count - self.video_last_log_count
                    elapsed = now - self.video_last_log_time
                    measured_fps = frames / elapsed if elapsed > 0 else 0.0
                    self.get_logger().info(
                        f'Video measured fps: {measured_fps:.2f} over {elapsed:.1f}s'
                    )
                    if measured_fps < 0.8 * float(self.video_fps):
                        self.get_logger().warn(
                            f'Actual video fps {measured_fps:.2f} is below target {self.video_fps}. '
                            'Camera/SDK may be limiting the rate.'
                        )
                    self.video_last_log_time = now
                    self.video_last_log_count = self.video_count
                
                if self.video_count % 30 == 0:
                    self.get_logger().info(f'Saved {self.video_count} video frames')
                
                # Do not sleep here; run as fast as frames arrive to avoid under-sampling
                
            except Exception as e:
                self.get_logger().error(f'Error in video capture thread: {str(e)}')
                time.sleep(frame_interval)

    def lidar_callback(self, msg):
        """Callback for lidar point cloud messages"""
        if not self.recording:
            self.recording = True
            self.start_time = time.time()
            self.get_logger().info('Started recording...')
            
            # Start video capture thread
            self.video_thread_running = True
            self.video_thread = threading.Thread(target=self.video_capture_thread)
            self.video_thread.daemon = True
            self.video_thread.start()
            self.get_logger().info('Video capture thread started')
        
        try:
            # Use arrival time (node clock) to align with video timestamps
            now_msg = self.get_clock().now().to_msg()
            timestamp_sec = now_msg.sec
            timestamp_nanosec = now_msg.nanosec
            
            # Convert PointCloud2 message to numpy array
            points_array = self.lidar_msg_to_numpy(msg, field_names=['x', 'y', 'z', 'intensity'])
            
            # Filter out invalid points (NaN and Inf values)
            valid_mask = np.all(np.isfinite(points_array), axis=1)
            
            if np.sum(valid_mask) == 0:
                self.get_logger().warn('Received point cloud with no valid points')
                return
            
            # Keep only valid points
            points_array = points_array[valid_mask]
            
            # Generate filename with frame count only (folder has timestamp)
            filename = f'frame_{self.lidar_count:06d}.bin'
            filepath = os.path.join(self.lidar_dir, filename)
            
            # Save as binary file (compatible with KITTI format: x, y, z, intensity as float32)
            points_array.astype(np.float32).tofile(filepath)
            
            with self.lidar_ts_lock:
                self.lidar_ts_writer.writerow([self.lidar_count, timestamp_sec, timestamp_nanosec])
                self.lidar_ts_file.flush()
            self.lidar_count += 1
            
            if self.lidar_count % 10 == 0:  # Log every 10 frames
                elapsed_time = time.time() - self.start_time
                self.get_logger().info(
                    f'Lidar: {self.lidar_count}, Video: {self.video_count}, '
                    f'Time: {elapsed_time:.1f}s'
                )
            
        except Exception as e:
            self.get_logger().error(f'Error processing lidar message: {str(e)}')

    def lidar_msg_to_numpy(self, msg, field_names=['x', 'y', 'z']):
        """
        Convert PointCloud2 message to numpy array.
        Returns array of shape (N, len(field_names))
        """
        # Get field info
        field_info = []
        for field_name in field_names:
            field = None
            for f in msg.fields:
                if f.name == field_name:
                    field = f
                    break
            if field is None:
                raise ValueError(f'Field {field_name} not found in PointCloud2 message')
            
            # Map datatype to struct format
            datatype_to_format = {
                1: 'b',  # INT8
                2: 'B',  # UINT8
                3: 'h',  # INT16
                4: 'H',  # UINT16
                5: 'i',  # INT32
                6: 'I',  # UINT32
                7: 'f',  # FLOAT32
                8: 'd',  # FLOAT64
            }
            
            format_char = datatype_to_format.get(field.datatype, 'f')
            field_info.append((field.offset, format_char))
        
        # Extract data
        point_step = msg.point_step
        num_points = len(msg.data) // point_step
        
        # Pre-allocate array
        points = np.zeros((num_points, len(field_names)), dtype=np.float32)
        
        for i in range(num_points):
            point_data = msg.data[i * point_step:(i + 1) * point_step]
            for j, (offset, format_char) in enumerate(field_info):
                value = struct.unpack_from(format_char, point_data, offset)[0]
                points[i, j] = float(value)
        
        return points


def main(args=None):
    rclpy.init(args=args)
    node = LidarVideoRecorderSDK2()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(
            f'Shutdown. Saved {node.lidar_count} lidar frames and {node.video_count} video frames.'
        )
        node.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
