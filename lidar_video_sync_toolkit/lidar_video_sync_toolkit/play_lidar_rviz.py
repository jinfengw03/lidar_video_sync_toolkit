#!/usr/bin/env python3
"""
Publish LiDAR .bin frames as PointCloud2 for RViz at a fixed playback rate.

Note: Playback uses a fixed-rate timer (derived from ``--fps`` or
``--total-time``) rather than reproducing original inter-frame sensor timing.
Assumes each .bin is float32 [x, y, z, intensity].
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
import re
import time
from typing import List, Optional, Sequence

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Header
    _ROS2_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:
    rclpy = None  # type: ignore[assignment]
    Node = object  # type: ignore[assignment,misc]
    PointCloud2 = None  # type: ignore[assignment,misc]
    PointField = None  # type: ignore[assignment,misc]
    Header = None  # type: ignore[assignment,misc]
    _ROS2_IMPORT_ERROR = exc

NS_PER_SEC = 1_000_000_000
_NS_DECIMAL = Decimal(NS_PER_SEC)


def _require_ros2() -> None:
    if _ROS2_IMPORT_ERROR is not None:
        raise RuntimeError(
            "ROS 2 Python dependencies (rclpy, sensor_msgs, std_msgs) are required "
            "for RViz playback. Source your ROS 2 environment before running."
        ) from _ROS2_IMPORT_ERROR


def _parse_decimal_to_ns(raw_value: str) -> int:
    try:
        dec = Decimal(raw_value.strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid numeric timestamp: {raw_value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite timestamp: {raw_value!r}")
    return int((dec * _NS_DECIMAL).to_integral_value(rounding=ROUND_HALF_UP))


_HEADER_CELL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_ .\-/]*$")


def _is_header_row(row: Sequence[str]) -> bool:
    """Return True only when every non-empty cell looks like a column header."""
    non_empty = [cell.strip() for cell in row if cell.strip()]
    return bool(non_empty) and all(_HEADER_CELL_RE.match(cell) for cell in non_empty)


def read_timestamps_ns(csv_path: Path) -> List[int]:
    """Read timestamp CSV strictly into integer nanoseconds.

    Supported formats (optional single textual header on the first non-empty line):
      - 3 columns: ``frame_idx,sec,nanosec`` (exact integer arithmetic)
      - 2 columns: ``frame_idx,timestamp_sec`` (strictly parses column 2; never falls back to frame_idx)
      - 1 column: ``timestamp_sec``
    """
    ts_ns: List[int] = []
    saw_non_empty = False
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        for line_no, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if not saw_non_empty:
                saw_non_empty = True
                if _is_header_row(row):
                    continue
            if len(row) == 3:
                try:
                    int(row[0].strip())
                    sec = int(row[1].strip())
                    nsec = int(row[2].strip())
                except ValueError as exc:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: invalid 3-column timestamp row {row!r}"
                    ) from exc
                if sec < 0 or nsec < 0 or nsec >= NS_PER_SEC:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: invalid (sec, nanosec) pair ({sec}, {nsec})"
                    )
                ts_ns.append(sec * NS_PER_SEC + nsec)
            elif len(row) == 2:
                try:
                    int(row[0].strip())
                except ValueError as exc:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: invalid frame_idx in 2-column row {row!r}"
                    ) from exc
                try:
                    value_ns = _parse_decimal_to_ns(row[1])
                except ValueError as exc:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: invalid timestamp in column 2: {row[1]!r}"
                    ) from exc
                if value_ns < 0:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: negative timestamp {row[1]!r}"
                    )
                ts_ns.append(value_ns)
            elif len(row) == 1:
                try:
                    value_ns = _parse_decimal_to_ns(row[0])
                except ValueError as exc:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: invalid timestamp {row[0]!r}"
                    ) from exc
                if value_ns < 0:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: negative timestamp {row[0]!r}"
                    )
                ts_ns.append(value_ns)
            else:
                raise ValueError(
                    f"{csv_path}: line {line_no}: expected 1, 2, or 3 columns, got {len(row)}: {row!r}"
                )
    if not ts_ns:
        raise ValueError(f"No numeric timestamps in {csv_path}")
    return ts_ns


def read_timestamps(csv_path: Path) -> List[float]:
    """Read timestamp CSV into float seconds preserving sub-second precision."""
    return [ns / NS_PER_SEC for ns in read_timestamps_ns(csv_path)]


def read_pairs(pairs_path: Path) -> List[Path]:
    bins: List[Path] = []
    with pairs_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        lidar_col = None
        if header:
            for i, name in enumerate(header):
                if name.strip().lower() == "lidar_bin":
                    lidar_col = i
                    break
        for row in reader:
            if not row:
                continue
            if lidar_col is None:
                # Fallback to legacy format: video_idx,lidar_idx,delta_s,video_png,lidar_bin
                lidar_col = 4 if len(row) > 4 else None
            if lidar_col is None or len(row) <= lidar_col:
                continue
            lidar_rel = row[lidar_col].strip()
            if not lidar_rel:
                continue
            p = Path(lidar_rel)
            if not p.is_absolute():
                cand = pairs_path.parent / p
                if cand.exists():
                    p = cand
                else:
                    cand2 = pairs_path.parent.parent / p
                    p = cand2 if cand2.exists() else cand
            bins.append(p)
    return bins


def normalize_time_units(timestamps: Sequence[float]) -> List[float]:
    arr = np.asarray(timestamps, dtype=float)
    if arr.size == 0:
        return []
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
    return [float(t / scale) for t in arr]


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
        raise ValueError(
            f"File {bin_path} size {data.size} is not divisible by 4 (x,y,z,intensity)"
        )
    return data.reshape(-1, 4)


class LidarBinPlayer(Node):
    def __init__(self, args):
        _require_ros2()
        super().__init__("lidar_bin_player")
        self.bin_dir: Optional[Path] = args.lidar_dir
        self.frame_id = args.frame_id
        self.loop = args.loop
        self.total_time = args.total_time
        self.pairs_path = args.pairs
        self.start_sec = args.start_sec
        if self.total_time and self.total_time > 0:
            self.target_fps = None
            self.period = None
        else:
            self.target_fps = args.fps
            self.period = 1.0 / self.target_fps if self.target_fps > 0 else 0.1

        if self.pairs_path is not None:
            if not self.pairs_path.exists():
                raise FileNotFoundError(f"Pairs file not found: {self.pairs_path}")
            self.bin_files = read_pairs(self.pairs_path)
            if not self.bin_files:
                raise ValueError(f"No lidar bins listed in pairs file {self.pairs_path}")
        else:
            if self.bin_dir is None:
                raise ValueError("lidar_dir is required when --pairs is not specified")
            timestamps_path = args.timestamps or self.bin_dir / "lidar_timestamps.csv"
            if not timestamps_path.exists():
                fallback = self.bin_dir / "timestamp.csv"
                if fallback.exists():
                    timestamps_path = fallback
            self.timestamps_ns = read_timestamps_ns(timestamps_path)
            self.timestamps_raw = [ns / NS_PER_SEC for ns in self.timestamps_ns]
            self.bin_files = sorted(self.bin_dir.glob("*.bin"))
            if not self.bin_files:
                raise FileNotFoundError(f"No .bin files under {self.bin_dir}")

            if len(self.timestamps_raw) != len(self.bin_files):
                self.get_logger().warn(
                    f"Timestamps count {len(self.timestamps_raw)} differs from bin files "
                    f"{len(self.bin_files)}; clipping to min."
                )
                count = min(len(self.timestamps_raw), len(self.bin_files))
                self.timestamps_raw = self.timestamps_raw[:count]
                self.bin_files = self.bin_files[:count]

            self.timestamps_s = normalize_time_units(self.timestamps_raw)

            if self.start_sec is not None:
                filtered_bins: List[Path] = []
                filtered_ts: List[float] = []
                for ts_s, b in zip(self.timestamps_s, self.bin_files):
                    if ts_s >= self.start_sec:
                        filtered_bins.append(b)
                        filtered_ts.append(ts_s)
                if not filtered_bins:
                    raise ValueError(f"No lidar frames at or after start_sec {self.start_sec}")
                self.bin_files = filtered_bins
                self.timestamps_s = filtered_ts

            # Relative times are kept for diagnostics; publishing uses a fixed timer.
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

        origin = str(self.pairs_path) if self.pairs_path is not None else str(self.bin_dir)
        self.get_logger().info(
            f"Publishing {self.total} frames from {origin} at fixed rate "
            f"~{self.target_fps:.3f} Hz ({self.total_time or (self.total * self.period):.3f}s) "
            f"to {args.topic} (frame_id={self.frame_id})"
        )

    def run(self) -> None:
        # Brief pause to allow user to prepare recording before publishing.
        time.sleep(2.0)
        self.timer = self.create_timer(self.period, self._on_timer)
        rclpy.spin(self)

    def _make_header(self):
        header = Header()
        # Fixed-rate playback stamps messages with the current ROS clock.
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


def create_cloud_xyzit(header, points: np.ndarray):
    _require_ros2()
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Publish LiDAR .bin files as PointCloud2 for RViz at a fixed rate "
            "(does not reproduce original inter-frame sensor timing)"
        )
    )
    parser.add_argument(
        "lidar_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Directory with .bin files and lidar_timestamps.csv (required unless --pairs is set)",
    )
    parser.add_argument(
        "--timestamps",
        type=Path,
        default=None,
        help="Path to lidar_timestamps.csv (fallback to timestamp.csv if absent)",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="/lidar/points",
        help="PointCloud2 topic to publish",
    )
    parser.add_argument(
        "--frame-id",
        type=str,
        default="lidar",
        help="Frame ID to set in the PointCloud2 header",
    )
    parser.add_argument("--loop", action="store_true", help="Loop playback")
    parser.add_argument(
        "--pairs",
        type=Path,
        default=None,
        help="Path to pairs CSV; plays only listed lidar bins without requiring lidar_dir",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=None,
        help="Start timestamp (seconds, matched after unit normalization) to begin playback",
    )
    parser.add_argument(
        "--total-time",
        type=float,
        default=None,
        help="Total fixed-rate playback duration in seconds; overrides --fps if provided",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Fixed playback rate in Hz (default: 10.0)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args, ros_args = parser.parse_known_args(argv)

    if args.pairs is None:
        if args.lidar_dir is None:
            parser.error("lidar_dir is required unless --pairs is provided")
        if not args.lidar_dir.exists():
            raise FileNotFoundError(f"Directory not found: {args.lidar_dir}")

    _require_ros2()
    rclpy.init(args=ros_args)
    node = None
    try:
        node = LidarBinPlayer(args)
        node.run()
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
