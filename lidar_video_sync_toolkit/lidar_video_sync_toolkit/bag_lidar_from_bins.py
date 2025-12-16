#!/usr/bin/env python3
"""
Convert LiDAR .bin frames plus timestamp CSV into a rosbag2 with PointCloud2 messages.
Assumes each .bin row is float32 [x, y, z, intensity].
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from builtin_interfaces.msg import Time
from mcap.writer import Writer
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from rclpy.serialization import serialize_message


def read_timestamps(csv_path: Path) -> List[Tuple[int, float]]:
    ts: List[Tuple[int, float]] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            try:
                # Expected format: frame_id, sec, nanosec
                if len(row) >= 3:
                    frame_id = int(row[0])
                    sec = float(row[1])
                    nsec = float(row[2])
                    ts.append((frame_id, sec + nsec * 1e-9))
                elif len(row) == 2:
                    frame_id = int(row[0])
                    sec = float(row[1])
                    ts.append((frame_id, sec))
                else:
                    # Fallback: single-column timestamp with implicit frame index order
                    ts.append((len(ts), float(row[0])))
            except ValueError:
                continue
    if not ts:
        raise ValueError(f"No numeric timestamps in {csv_path}")
    return ts


def to_ros_time(stamp_s: float) -> Time:
    msg = Time()
    msg.sec = int(stamp_s)
    msg.nanosec = int((stamp_s - msg.sec) * 1e9)
    return msg


def load_point_cloud(bin_path: Path) -> np.ndarray:
    data = np.fromfile(bin_path, dtype=np.float32)
    if data.size % 4 != 0:
        raise ValueError(f"File {bin_path} size {data.size} is not divisible by 4 (x,y,z,intensity)")
    return data.reshape(-1, 4)


def create_cloud_xyzit(header: Header, points: np.ndarray) -> PointCloud2:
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


def make_monotonic(times: Sequence[float], min_gap: float = 1e-6) -> List[float]:
    out: List[float] = []
    last = None
    for t in times:
        if last is None:
            out.append(float(t))
            last = out[-1]
            continue
        candidate = float(t)
        if candidate <= last:
            candidate = last + min_gap
        out.append(candidate)
        last = candidate
    return out


def write_bag(bin_dir: Sequence[Path], timestamps_abs: Sequence[float], output: Path, topic: str, frame_id: str) -> None:
    bin_files = list(bin_dir)
    if not bin_files:
        raise FileNotFoundError(f"No .bin files under {bin_dir}")

    if len(timestamps_abs) != len(bin_files):
        print(f"Warning: {len(timestamps_abs)} timestamps vs {len(bin_files)} bin files; clipping to min.")
        n = min(len(timestamps_abs), len(bin_files))
        timestamps_abs = timestamps_abs[:n]
        bin_files = bin_files[:n]

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("wb") as f:
        writer = Writer(f)
        writer.start(profile="ros2", library="lidar_video_sync_toolkit")

        # Minimal schema entry; MCAP requires a schema_id for channels. The data payload
        # is left empty because the CDR payload already contains full type info.
        schema_id = writer.register_schema(
            name="sensor_msgs/msg/PointCloud2",
            encoding="ros2msg",
            data=b"",
        )

        chan_id = writer.register_channel(
            topic=topic,
            message_encoding="cdr",
            schema_id=schema_id,
        )

        for idx, (ts_abs, bin_path) in enumerate(zip(timestamps_abs, bin_files)):
            pts = load_point_cloud(bin_path)
            header = Header()
            header.frame_id = frame_id
            # Preserve original absolute timestamp in the header.
            header.stamp = to_ros_time(ts_abs)
            msg = create_cloud_xyzit(header, pts)
            raw = serialize_message(msg)
            log_time = int(ts_abs * 1e9)
            writer.add_message(
                channel_id=chan_id,
                log_time=log_time,
                publish_time=log_time,
                data=raw,
            )
            if (idx + 1) % 100 == 0:
                print(f"Wrote {idx + 1} / {len(bin_files)} frames")

        writer.finish()

    print(f"Done. Bag written to {output}")


def main() -> None:
    default_dir = Path.home() / "Videos/20251213_151248/lidar"
    parser = argparse.ArgumentParser(description="Convert LiDAR .bin + timestamps to rosbag2")
    parser.add_argument("lidar_dir", type=Path, nargs="?", default=default_dir, help="Directory with .bin files and lidar_timestamps.csv")
    parser.add_argument("--timestamps", type=Path, default=None, help="Path to lidar_timestamps.csv (fallback to timestamp.csv)")
    parser.add_argument("--output", type=Path, default=None, help="Output bag directory (default: lidar_dir/lidar_bag)")
    parser.add_argument("--topic", type=str, default="/lidar/points", help="Topic name to write")
    parser.add_argument("--frame-id", type=str, default="lidar", help="Frame ID for PointCloud2 header")

    args = parser.parse_args()

    if not args.lidar_dir.exists():
        raise FileNotFoundError(f"Directory not found: {args.lidar_dir}")

    ts_path = args.timestamps or args.lidar_dir / "lidar_timestamps.csv"
    if not ts_path.exists():
        fallback = args.lidar_dir / "timestamp.csv"
        if fallback.exists():
            ts_path = fallback
    if not ts_path.exists():
        raise FileNotFoundError(f"Timestamp file not found: {ts_path}")

    ts_pairs = read_timestamps(ts_path)
    ts_map: Dict[int, float] = {fid: ts for fid, ts in ts_pairs}

    def extract_frame_id(p: Path) -> int | None:
        m = re.search(r"(\d+)$", p.stem)
        return int(m.group(1)) if m else None

    matched_bins: List[Path] = []
    matched_ts_abs: List[float] = []
    for bin_path in sorted(args.lidar_dir.glob("*.bin")):
        fid = extract_frame_id(bin_path)
        if fid is None or fid not in ts_map:
            continue
        matched_bins.append(bin_path)
        matched_ts_abs.append(ts_map[fid])

    if not matched_bins:
        raise ValueError("No bin files matched frame IDs in timestamp CSV")

    # Recompute timing using only matched subset.
    # Ensure playback ordering is non-decreasing; tiny bumps only when needed.
    matched_ts_abs = make_monotonic(matched_ts_abs)

    output = args.output or (args.lidar_dir / "lidar_bag")

    write_bag(
        bin_dir=matched_bins,
        timestamps_abs=matched_ts_abs,
        output=output,
        topic=args.topic,
        frame_id=args.frame_id,
    )


if __name__ == "__main__":
    main()
