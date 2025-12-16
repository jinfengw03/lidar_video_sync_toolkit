#!/usr/bin/env python3
"""
Publish LiDAR .bin frames as PointCloud2 for RViz.
Assumes each .bin is float32 [x, y, z, intensity].
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import List, Sequence

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


def read_timestamps(csv_path: Path) -> List[float]:
    ts: List[float] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            try:
                if len(row) == 1:
                    ts.append(float(row[0]))
                else:
                    try:
                        ts.append(float(row[1]))
                    except ValueError:
                        ts.append(float(row[0]))
            except ValueError:
                continue
    if not ts:
        raise ValueError(f"No numeric timestamps in {csv_path}")
    return ts


def read_pairs(pairs_path: Path) -> List[Path]:
    bins: List[Path] = []
    with pairs_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        # Determine the column index for lidar_bin.
        lidar_col = None
        if header:
            for i, name in enumerate(header):
                if name.strip().lower() == "lidar_bin":
                    lidar_col = i
                    break
        for row in reader:
            if lidar_col is None:
                # Fallback to legacy format: video_idx,lidar_idx,delta_s,video_png,lidar_bin
                lidar_col = 4 if len(row) > 4 else None
            if lidar_col is None or len(row) <= lidar_col:
                continue
            lidar_rel = row[lidar_col]
            p = Path(lidar_rel)
            if not p.is_absolute():
                cand = pairs_path.parent / p
                if cand.exists():
                    p = cand
                else:
                    cand2 = pairs_path.parent.parent / p
                    if cand2.exists():
                        p = cand2
                    else:
                        p = cand
            bins.append(p)
    return bins


def normalize_time_units(timestamps: Sequence[float]) -> List[float]:
    arr = np.asarray(timestamps, dtype=float)
    diffs = np.diff(arr)
    diffs = diffs[diffs > 0]
    scale = 1.0
    if diffs.size:
        median_dt = float(np.median(diffs))
        if median_dt > 1e7:
            scale = 1e9
        elif median_dt > 1e4:
            scale = 1e6
        elif median_dt > 1e1:
            scale = 1e3
    else:
        max_ts = float(np.max(arr))
        if max_ts > 1e12:
            scale = 1e9
        elif max_ts > 1e9:
            scale = 1e6
        elif max_ts > 1e6:
            scale = 1e3
    return [t / scale for t in arr]


def estimate_fps(timestamps_s: Sequence[float]) -> float:
    if len(timestamps_s) < 2:
        return 0.0
    diffs = np.diff(np.asarray(timestamps_s, dtype=float))
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return 0.0
    median_dt = float(np.median(diffs))
    duration = timestamps_s[-1] - timestamps_s[0]
    fps_candidates = []
    if median_dt > 0:
        fps_candidates.append(1.0 / median_dt)
    if duration > 0:
        fps_candidates.append((len(timestamps_s) - 1) / duration)
    if not fps_candidates:
        return 0.0
    return float(np.median(fps_candidates))


def load_point_cloud(bin_path: Path) -> np.ndarray:
    data = np.fromfile(bin_path, dtype=np.float32)
    if data.size % 4 != 0:
        raise ValueError(f"File {bin_path} size {data.size} is not divisible by 4 (x,y,z,intensity)")
    return data.reshape(-1, 4)


class LidarBinPlayer(Node):
    def __init__(self, args):
        super().__init__("lidar_bin_player")
        self.bin_dir: Path = args.lidar_dir
        self.frame_id = args.frame_id
        self.loop = args.loop
        self.total_time = args.total_time
        self.pairs_path = args.pairs
        self.start_sec = args.start_sec
        if self.total_time and self.total_time > 0:
            # Derive FPS from total playback time and frame count later, default placeholder.
            self.target_fps = None
            self.period = None
        else:
            self.target_fps = args.fps
            self.period = 1.0 / self.target_fps if self.target_fps > 0 else 0.1
        if self.pairs_path:
            if not self.pairs_path.exists():
                raise FileNotFoundError(f"Pairs file not found: {self.pairs_path}")
            self.bin_files = read_pairs(self.pairs_path)
            if not self.bin_files:
                raise ValueError(f"No lidar bins listed in pairs file {self.pairs_path}")
        else:
            timestamps_path = args.timestamps or self.bin_dir / "lidar_timestamps.csv"
            if not timestamps_path.exists():
                fallback = self.bin_dir / "timestamp.csv"
                if fallback.exists():
                    timestamps_path = fallback
            self.timestamps_raw = read_timestamps(timestamps_path)
            self.bin_files = sorted(self.bin_dir.glob("*.bin"))
            if not self.bin_files:
                raise FileNotFoundError(f"No .bin files under {self.bin_dir}")

            if len(self.timestamps_raw) != len(self.bin_files):
                self.get_logger().warn(
                    f"Timestamps count {len(self.timestamps_raw)} differs from bin files {len(self.bin_files)}; clipping to min."
                )
                count = min(len(self.timestamps_raw), len(self.bin_files))
                self.timestamps_raw = self.timestamps_raw[:count]
                self.bin_files = self.bin_files[:count]

            if self.start_sec is not None:
                filtered_bins: List[Path] = []
                filtered_ts: List[float] = []
                for ts_val, b in zip(self.timestamps_raw, self.bin_files):
                    if int(ts_val) >= self.start_sec:
                        filtered_bins.append(b)
                        filtered_ts.append(ts_val)
                if not filtered_bins:
                    raise ValueError(f"No lidar frames at or after start_sec {self.start_sec}")
                self.bin_files = filtered_bins
                self.timestamps_raw = filtered_ts

            self.timestamps_s = normalize_time_units(self.timestamps_raw)
            # Relative times (kept but unused when fps override is active)
            t0 = self.timestamps_s[0]
            self.rel_times = [float(t - t0) for t in self.timestamps_s]

        self.publisher = self.create_publisher(PointCloud2, args.topic, 1)

        self.idx = 0
        self.total = len(self.bin_files)

        if self.total_time and self.total_time > 0:
            self.period = float(self.total_time) / max(self.total, 1)
            self.target_fps = 1.0 / self.period if self.period > 0 else 0.0
        if not self.period or self.period <= 0:
            self.period = 0.1
        if not self.target_fps or self.target_fps <= 0:
            self.target_fps = 1.0 / self.period

        origin = str(self.pairs_path) if self.pairs_path else str(self.bin_dir)
        self.get_logger().info(
            f"Publishing {self.total} frames from {origin} over {self.total_time or (self.total * self.period):.3f}s at ~{self.target_fps:.3f} Hz to {args.topic} (frame_id={self.frame_id})"
        )

    def run(self) -> None:
        # Brief pause to allow user to prepare recording before publishing.
        time.sleep(2.0)
        # Fixed-rate publishing using timer at target_fps.
        self.timer = self.create_timer(self.period, self._on_timer)
        rclpy.spin(self)

    def _make_header(self):
        header = Header()
        # Use current clock time for header stamps in fixed-rate mode.
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.frame_id
        return header

    def _on_timer(self) -> None:
        if self.idx >= self.total:
            if self.loop:
                self.idx = 0
            else:
                self.get_logger().info("Finished all frames; shutting down.")
                rclpy.shutdown()
                return

        bin_path = self.bin_files[self.idx]
        points = load_point_cloud(bin_path)
        if points.size == 0:
            self.get_logger().warn(f"Empty cloud at {bin_path}")
        else:
            header = self._make_header()
            cloud_msg = create_cloud_xyzit(header, points)
            self.publisher.publish(cloud_msg)

        self.idx += 1


def create_cloud_xyzit(header: Header, points: np.ndarray) -> PointCloud2:
    # Ensure correct shape and dtype.
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 4:
        raise ValueError(f"Expected Nx4 array for x,y,z,intensity, got shape {pts.shape}")

    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = pts.shape[0]
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


def main() -> None:
    default_dir = Path.home() / "Videos/20251213_151248/lidar"
    parser = argparse.ArgumentParser(description="Publish LiDAR .bin files as PointCloud2 for RViz, respecting per-frame timestamps")
    parser.add_argument("lidar_dir", type=Path, nargs="?", default=default_dir, help="Directory with .bin files and lidar_timestamps.csv")
    parser.add_argument("--timestamps", type=Path, default=None, help="Path to lidar_timestamps.csv (fallback to timestamp.csv if absent)")
    parser.add_argument("--topic", type=str, default="/lidar/points", help="PointCloud2 topic to publish")
    parser.add_argument("--frame-id", type=str, default="lidar", help="Frame ID to set in the PointCloud2 header")
    parser.add_argument("--loop", action="store_true", help="Loop playback")
    parser.add_argument("--pairs", type=Path, default=None, help="Path to pairs.csv; plays only listed lidar bins")
    parser.add_argument("--start-sec", type=int, default=None, help="UTC start time (seconds) to begin playback; filters lidar_timestamps.csv")
    parser.add_argument("--total-time", type=float, default=None, help="Total playback duration in seconds; overrides fps if provided")
    parser.add_argument("--fps", type=float, default=10.0, help="Fixed playback rate in Hz")

    args, ros_args = parser.parse_known_args()
    if not args.lidar_dir.exists():
        raise FileNotFoundError(f"Directory not found: {args.lidar_dir}")

    rclpy.init(args=ros_args)
    try:
        node = LidarBinPlayer(args)
        node.run()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
