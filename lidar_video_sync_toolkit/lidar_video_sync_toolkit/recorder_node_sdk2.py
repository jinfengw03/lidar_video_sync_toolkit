#!/usr/bin/env python3
"""Unitree B2 synchronized LiDAR + front-camera recorder ROS 2 node.

Timestamp semantics:
- Video timestamps (``video/video_timestamps.csv``) record the **host-side**
  ROS clock immediately after ``FrontVideoClient.GetImageSample()`` returns,
  before JPEG decoding and video encoding. They are not hardware exposure stamps.
- LiDAR timestamps (``lidar/lidar_timestamps.csv``) record the host-side ROS
  clock on message arrival in ``lidar_callback``.
"""

from __future__ import annotations

import csv
from datetime import datetime
import os
import threading
import time
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2
    _ROS2_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:
    rclpy = None  # type: ignore[assignment]
    Node = object  # type: ignore[assignment,misc]
    PointCloud2 = None  # type: ignore[assignment,misc]
    _ROS2_IMPORT_ERROR = exc

# ROS sensor_msgs/PointField datatype codes -> (numpy base dtype char, itemsize bytes)
_POINTFIELD_DATATYPES: Dict[int, Tuple[str, int]] = {
    1: ('i1', 1),  # INT8
    2: ('u1', 1),  # UINT8
    3: ('i2', 2),  # INT16
    4: ('u2', 2),  # UINT16
    5: ('i4', 4),  # INT32
    6: ('u4', 4),  # UINT32
    7: ('f4', 4),  # FLOAT32
    8: ('f8', 8),  # FLOAT64
}


def _load_unitree_sdk2():
    """Import Unitree SDK2 lazily so this module can be imported without it."""
    try:
        from unitree_sdk2py.b2.front_video.front_video_client import FrontVideoClient
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    except ImportError as exc:
        raise RuntimeError(
            "unitree_sdk2py is not installed. Install it with: pip install unitree_sdk2py"
        ) from exc
    return ChannelFactoryInitialize, FrontVideoClient


def _open_video_writer(video_filename: str, fps: float, width: int, height: int):
    """Open an MP4 VideoWriter preferring H.264 (``avc1``) with ``mp4v`` fallback."""
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid frame dimensions ({width}x{height}) for {video_filename}")

    for codec in ('avc1', 'mp4v'):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(video_filename, fourcc, float(fps), (width, height))
        if writer.isOpened():
            return writer, codec
        writer.release()

    if os.path.exists(video_filename) and os.path.getsize(video_filename) == 0:
        os.remove(video_filename)
    raise RuntimeError(
        f"Failed to open VideoWriter for {video_filename} with both 'avc1' and 'mp4v' codecs."
    )


def lidar_msg_to_numpy(
    msg,
    field_names: Sequence[str] = ('x', 'y', 'z'),
) -> np.ndarray:
    """Convert a ``sensor_msgs/PointCloud2`` message to an ``(N, K)`` float32 array.

    Uses a vectorized NumPy structured-dtype view respecting field offsets,
    ``point_step``, ``row_step`` (for organized clouds with row padding), and
    ``is_bigendian``.
    """
    field_names = tuple(field_names)
    if not field_names:
        return np.empty((0, 0), dtype=np.float32)

    field_map = {f.name: f for f in msg.fields}
    point_step = int(msg.point_step)
    if point_step <= 0:
        raise ValueError(f'Invalid point_step: {point_step}')

    endian = '>' if bool(getattr(msg, 'is_bigendian', False)) else '<'
    names = []
    formats = []
    offsets = []

    for name in field_names:
        field = field_map.get(name)
        if field is None:
            raise ValueError(f'Field {name} not found in PointCloud2 message')
        if field.datatype not in _POINTFIELD_DATATYPES:
            raise ValueError(
                f'Unsupported PointField datatype {field.datatype} for field {name}'
            )
        if int(getattr(field, 'count', 1)) != 1:
            raise ValueError(
                f'Field {name} has unsupported count={field.count}; only count=1 is supported'
            )
        base_fmt, itemsize = _POINTFIELD_DATATYPES[field.datatype]
        offset = int(field.offset)
        if offset < 0 or offset + itemsize > point_step:
            raise ValueError(
                f'Field {name} (offset={offset}, size={itemsize}) exceeds point_step={point_step}'
            )
        names.append(name)
        formats.append(endian + base_fmt)
        offsets.append(offset)

    raw_bytes = memoryview(msg.data)
    height = int(getattr(msg, 'height', 1))
    width = int(getattr(msg, 'width', 0))
    row_step = int(getattr(msg, 'row_step', 0))

    struct_dtype = np.dtype({
        'names': names,
        'formats': formats,
        'offsets': offsets,
        'itemsize': point_step,
    })

    if height > 1 and width > 0:
        min_row_bytes = width * point_step
        effective_row_step = row_step if row_step > 0 else min_row_bytes
        if effective_row_step < min_row_bytes:
            raise ValueError(
                f'Invalid row_step={effective_row_step} < width * point_step ({min_row_bytes})'
            )
        expected_bytes = height * effective_row_step
        if len(raw_bytes) < expected_bytes:
            raise ValueError(
                f'PointCloud2 buffer too short: got {len(raw_bytes)} bytes, '
                f'expected at least {expected_bytes}'
            )
        if effective_row_step == min_row_bytes:
            structured = np.frombuffer(
                raw_bytes[:expected_bytes], dtype=struct_dtype, count=height * width
            )
        else:
            rows = np.frombuffer(
                raw_bytes[:expected_bytes], dtype=np.uint8
            ).reshape(height, effective_row_step)
            packed = np.ascontiguousarray(rows[:, :min_row_bytes])
            structured = np.frombuffer(
                packed, dtype=struct_dtype, count=height * width
            )
    else:
        num_points = len(raw_bytes) // point_step
        if width > 0 and height == 1 and width < num_points:
            num_points = width
        if num_points == 0:
            return np.empty((0, len(names)), dtype=np.float32)
        structured = np.frombuffer(
            raw_bytes[:num_points * point_step], dtype=struct_dtype, count=num_points
        )

    out = np.empty((structured.shape[0], len(names)), dtype=np.float32)
    for col, name in enumerate(names):
        out[:, col] = structured[name].astype(np.float32, copy=False)
    return out


class LidarVideoRecorderSDK2(Node):
    def __init__(self):
        if _ROS2_IMPORT_ERROR is not None:
            raise RuntimeError(
                'ROS 2 Python dependencies (rclpy, sensor_msgs) are required to run '
                'recorder_node_sdk2.'
            ) from _ROS2_IMPORT_ERROR

        channel_factory_init, front_video_client_cls = _load_unitree_sdk2()

        super().__init__('lidar_video_sync_toolkit_sdk2')
        self.declare_parameter('output_base_dir', '~/Videos')
        self.declare_parameter('lidar_topic', '/rslidar_points')
        self.declare_parameter('video_fps', 10)
        self.declare_parameter('network_interface', '')

        output_base_dir = os.path.expanduser(self.get_parameter('output_base_dir').value)
        self.lidar_topic = self.get_parameter('lidar_topic').value
        self.video_fps = float(self.get_parameter('video_fps').value)
        network_interface = self.get_parameter('network_interface').value

        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = os.path.join(output_base_dir, self.session_id)

        self.lidar_count = 0
        self.video_count = 0
        self.start_time = None
        self.recording = False
        self.video_fps_log_period = 5.0
        self.video_last_log_time = None
        self.video_last_log_count = 0

        self.video_writer = None
        self.video_filename = None
        self.video_thread = None
        self.video_thread_running = False
        self._cleanup_lock = threading.Lock()
        self._cleaned_up = False
        self._defer_video_resource_cleanup = False

        self.lidar_dir = os.path.join(self.output_dir, 'lidar')
        self.video_dir = os.path.join(self.output_dir, 'video')
        os.makedirs(self.lidar_dir, exist_ok=True)
        os.makedirs(self.video_dir, exist_ok=True)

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

        if network_interface:
            channel_factory_init(0, network_interface)
            self.get_logger().info(f'Initialized Unitree SDK2 with interface: {network_interface}')
        else:
            channel_factory_init(0)
            self.get_logger().info('Initialized Unitree SDK2 with default interface')

        self.front_client = front_video_client_cls()
        self.front_client.SetTimeout(3.0)
        self.front_client.Init()
        self.get_logger().info('Front camera client initialized')

        self.lidar_subscription = self.create_subscription(
            PointCloud2,
            self.lidar_topic,
            self.lidar_callback,
            10,
        )

        self.get_logger().info('Lidar Video Recorder SDK2 node started.')
        self.get_logger().info(f'Session ID: {self.session_id}')
        self.get_logger().info(f'Output directory: {self.output_dir}')
        self.get_logger().info(f'Lidar topic: {self.lidar_topic}')
        self.get_logger().info(f'Video FPS: {self.video_fps}')
        self.get_logger().info('Recording will continue until you stop it (Ctrl+C)')
        self.get_logger().info('Waiting for messages...')

    def _release_video_resources(self):
        with self.video_ts_lock:
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
                self.get_logger().info(f'Video saved to: {self.video_filename}')
            if self.video_ts_file is not None:
                if not self.video_ts_file.closed:
                    self.video_ts_file.close()
                self.video_ts_file = None

    def cleanup(self, join_timeout: float = 5.0):
        """Idempotently stop the capture thread and release shared resources.

        If the capture thread is still alive after ``join_timeout``, video writer
        and video timestamp file release is deferred to the capture thread's
        ``finally`` block so the main thread never closes active resources.
        """
        with self._cleanup_lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            self.video_thread_running = False
            thread = self.video_thread

        thread_alive = False
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=join_timeout)
            thread_alive = thread.is_alive()

        if thread_alive:
            with self._cleanup_lock:
                self._defer_video_resource_cleanup = True
            self.get_logger().warn(
                'Video capture thread did not stop within timeout; deferring '
                'video writer/timestamp release to capture thread exit.'
            )
        else:
            self._release_video_resources()

        with self.lidar_ts_lock:
            if self.lidar_ts_file is not None:
                if not self.lidar_ts_file.closed:
                    self.lidar_ts_file.close()
                self.lidar_ts_file = None

    def video_capture_thread(self):
        """Continuously capture video frames from Unitree SDK2."""
        frame_interval = 1.0 / self.video_fps if self.video_fps > 0 else 0.1

        try:
            while self.video_thread_running:
                try:
                    code, data = self.front_client.GetImageSample()
                    if code != 0:
                        self.get_logger().warn(f'Failed to get video frame. Code: {code}')
                        time.sleep(frame_interval)
                        continue

                    # Host-side acquisition timestamp (not hardware sensor exposure time),
                    # sampled immediately upon receiving bytes from the SDK.
                    t_msg = self.get_clock().now().to_msg()

                    img_array = np.frombuffer(bytes(data), dtype=np.uint8)
                    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    if frame is None:
                        self.get_logger().warn('Failed to decode video frame')
                        time.sleep(frame_interval)
                        continue

                    if self.video_writer is None:
                        height, width = frame.shape[:2]
                        self.video_filename = os.path.join(self.video_dir, 'front.mp4')
                        writer, codec = _open_video_writer(
                            self.video_filename, self.video_fps, width, height
                        )
                        if codec != 'avc1':
                            self.get_logger().warn(
                                'H.264 (avc1) not available, falling back to mp4v'
                            )
                        with self.video_ts_lock:
                            self.video_writer = writer
                        self.get_logger().info(
                            f'Created video file: {self.video_filename} '
                            f'({width}x{height}@{self.video_fps}fps, codec={codec})'
                        )

                    with self.video_ts_lock:
                        if self.video_writer is None or self.video_ts_file is None or self.video_ts_file.closed:
                            break
                        self.video_writer.write(frame)
                        self.video_ts_writer.writerow(
                            [self.video_count, t_msg.sec, t_msg.nanosec]
                        )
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
                        if measured_fps < 0.8 * self.video_fps:
                            self.get_logger().warn(
                                f'Actual video fps {measured_fps:.2f} is below target '
                                f'{self.video_fps}. Camera/SDK may be limiting the rate.'
                            )
                        self.video_last_log_time = now
                        self.video_last_log_count = self.video_count

                    if self.video_count % 30 == 0:
                        self.get_logger().info(f'Saved {self.video_count} video frames')
                except Exception as exc:
                    self.get_logger().error(f'Error in video capture thread: {exc}')
                    time.sleep(frame_interval)
        finally:
            with self._cleanup_lock:
                should_release = self._defer_video_resource_cleanup
            if should_release:
                self._release_video_resources()

    def lidar_callback(self, msg):
        """Callback for LiDAR PointCloud2 messages."""
        if not self.recording:
            self.recording = True
            self.start_time = time.time()
            self.get_logger().info('Started recording...')

            self.video_thread_running = True
            self.video_thread = threading.Thread(target=self.video_capture_thread)
            self.video_thread.daemon = True
            self.video_thread.start()
            self.get_logger().info('Video capture thread started')

        try:
            # Host-side arrival time (node clock) aligned with video acquisition timestamps.
            now_msg = self.get_clock().now().to_msg()
            timestamp_sec = now_msg.sec
            timestamp_nanosec = now_msg.nanosec

            points_array = self.lidar_msg_to_numpy(msg, field_names=['x', 'y', 'z', 'intensity'])
            valid_mask = np.all(np.isfinite(points_array), axis=1)
            if not np.any(valid_mask):
                self.get_logger().warn('Received point cloud with no valid points')
                return

            points_array = points_array[valid_mask]
            filename = f'frame_{self.lidar_count:06d}.bin'
            filepath = os.path.join(self.lidar_dir, filename)
            points_array.astype(np.float32).tofile(filepath)

            with self.lidar_ts_lock:
                if self.lidar_ts_file is None or self.lidar_ts_file.closed:
                    return
                self.lidar_ts_writer.writerow(
                    [self.lidar_count, timestamp_sec, timestamp_nanosec]
                )
                self.lidar_ts_file.flush()
            self.lidar_count += 1

            if self.lidar_count % 10 == 0:
                elapsed_time = time.time() - self.start_time
                self.get_logger().info(
                    f'Lidar: {self.lidar_count}, Video: {self.video_count}, '
                    f'Time: {elapsed_time:.1f}s'
                )
        except Exception as exc:
            self.get_logger().error(f'Error processing lidar message: {exc}')

    def lidar_msg_to_numpy(self, msg, field_names=('x', 'y', 'z')):
        """Convert a PointCloud2 message to an ``(N, len(field_names))`` float32 array."""
        return lidar_msg_to_numpy(msg, field_names=field_names)


def main(args=None):
    if _ROS2_IMPORT_ERROR is not None:
        raise RuntimeError(
            'ROS 2 Python dependencies (rclpy, sensor_msgs) are required to run '
            'recorder_node_sdk2.'
        ) from _ROS2_IMPORT_ERROR

    rclpy.init(args=args)
    node = None
    try:
        node = LidarVideoRecorderSDK2()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.get_logger().info(
                f'Shutdown. Saved {node.lidar_count} lidar frames and {node.video_count} video frames.'
            )
            node.cleanup()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
