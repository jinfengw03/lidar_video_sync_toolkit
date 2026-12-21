#!/usr/bin/env python3
"""
Convert LiDAR .bin frames plus timestamp CSV into a standard ROS 2 rosbag2
directory using the MCAP storage plugin (``metadata.yaml`` + ``*_0.mcap``).

Assumes each .bin file contains float32 ``[x, y, z, intensity]`` rows.
Timestamps are handled as exact integer nanoseconds without silently modifying
duplicate or decreasing source timestamps.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from builtin_interfaces.msg import Time
    from rclpy.serialization import serialize_message
    import rosbag2_py
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Header
    _ROS2_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:
    Time = None  # type: ignore[assignment,misc]
    serialize_message = None  # type: ignore[assignment]
    rosbag2_py = None  # type: ignore[assignment]
    PointCloud2 = None  # type: ignore[assignment,misc]
    PointField = None  # type: ignore[assignment,misc]
    Header = None  # type: ignore[assignment,misc]
    _ROS2_IMPORT_ERROR = exc

NS_PER_SEC = 1_000_000_000
_NS_DECIMAL = Decimal(NS_PER_SEC)


def _require_ros2() -> None:
    if _ROS2_IMPORT_ERROR is not None:
        raise RuntimeError(
            "ROS 2 dependencies (rosbag2_py, rosbag2_storage_mcap, rclpy, "
            "sensor_msgs, std_msgs, builtin_interfaces) are required to export "
            "a standard rosbag2 MCAP directory."
        ) from _ROS2_IMPORT_ERROR


def decimal_seconds_to_ns(raw_value: str) -> int:
    """Convert a decimal-seconds string to exact integer nanoseconds."""
    try:
        dec = Decimal(raw_value.strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid timestamp value: {raw_value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite timestamp value: {raw_value!r}")
    return int((dec * _NS_DECIMAL).to_integral_value(rounding=ROUND_HALF_UP))


def parse_timestamp_row_to_ns(row: Sequence[str], fallback_idx: int) -> Tuple[int, int]:
    """Parse one CSV row into ``(frame_id, timestamp_ns)``.

    Supported formats:
      - 3+ columns: ``frame_id,sec,nanosec`` (exact integer arithmetic)
      - 2 columns: ``frame_id,sec_decimal`` (exact ``Decimal`` conversion)
      - 1 column: ``sec_decimal`` (implicit ``fallback_idx``)
    """
    if len(row) >= 3:
        frame_id = int(row[0].strip())
        sec = int(row[1].strip())
        nsec = int(row[2].strip())
        if sec < 0 or nsec < 0 or nsec >= NS_PER_SEC:
            raise ValueError(
                f"Invalid (sec, nanosec) timestamp ({sec}, {nsec}): "
                f"sec must be >= 0 and 0 <= nanosec < {NS_PER_SEC}"
            )
        return frame_id, sec * NS_PER_SEC + nsec
    if len(row) == 2:
        frame_id = int(row[0].strip())
        t_ns = decimal_seconds_to_ns(row[1])
        if t_ns < 0:
            raise ValueError(f"Negative timestamp {row[1]!r} is invalid")
        return frame_id, t_ns
    if len(row) == 1:
        t_ns = decimal_seconds_to_ns(row[0])
        if t_ns < 0:
            raise ValueError(f"Negative timestamp {row[0]!r} is invalid")
        return fallback_idx, t_ns
    raise ValueError("Empty timestamp CSV row")


def read_timestamps_ns(csv_path: Path) -> List[Tuple[int, int]]:
    """Read timestamp CSV into exact ``(frame_id, timestamp_ns)`` tuples."""
    ts: List[Tuple[int, int]] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        for row_idx, row in enumerate(reader):
            if not row or all(not cell.strip() for cell in row):
                continue
            try:
                ts.append(parse_timestamp_row_to_ns(row, fallback_idx=len(ts)))
            except ValueError as exc:
                # Skip a header row on the first non-empty line or non-numeric labels;
                # propagate explicit range validation failures.
                msg = str(exc)
                if "Invalid (sec, nanosec)" in msg or "Negative timestamp" in msg:
                    raise
                if row_idx == 0:
                    continue
                raise
    if not ts:
        raise ValueError(f"No numeric timestamps in {csv_path}")
    return ts


def inspect_timestamps_ns(timestamps_ns: Sequence[int]) -> Dict[str, List[int]]:
    """Detect negative, duplicate (globally), and decreasing timestamps without altering them."""
    invalid_indices: List[int] = []
    duplicate_indices: List[int] = []
    decreasing_indices: List[int] = []

    seen = set()
    prev: Optional[int] = None
    for idx, t_ns in enumerate(timestamps_ns):
        if t_ns < 0:
            invalid_indices.append(idx)
        if t_ns in seen:
            duplicate_indices.append(idx)
        else:
            seen.add(t_ns)
        if prev is not None and t_ns < prev:
            decreasing_indices.append(idx)
        prev = t_ns

    return {
        "invalid_indices": invalid_indices,
        "duplicate_indices": duplicate_indices,
        "decreasing_indices": decreasing_indices,
    }


def to_ros_time(stamp_ns: int):
    """Construct a ``builtin_interfaces/msg/Time`` from integer nanoseconds."""
    _require_ros2()
    if stamp_ns < 0:
        raise ValueError(f"ROS timestamp must be non-negative, got {stamp_ns}")
    sec, nanosec = divmod(int(stamp_ns), NS_PER_SEC)
    msg = Time()
    msg.sec = sec
    msg.nanosec = nanosec
    return msg


def stamp_ns_to_sec_nsec(stamp_ns: int) -> Tuple[int, int]:
    """Split non-negative integer nanoseconds into exact ``(sec, nanosec)``."""
    if stamp_ns < 0:
        raise ValueError(f"Timestamp must be non-negative, got {stamp_ns}")
    return divmod(int(stamp_ns), NS_PER_SEC)


def load_point_cloud(bin_path: Path) -> np.ndarray:
    data = np.fromfile(bin_path, dtype=np.float32)
    if data.size % 4 != 0:
        raise ValueError(
            f"File {bin_path} size {data.size} is not divisible by 4 (x,y,z,intensity)"
        )
    return data.reshape(-1, 4)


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


def create_topic_metadata(
    rosbag2_py_mod,
    topic: str,
    msg_type: str = "sensor_msgs/msg/PointCloud2",
    serialization_format: str = "cdr",
):
    """Build ``rosbag2_py.TopicMetadata`` across Humble and Iron/Jazzy+ APIs."""
    kwargs = {
        "name": topic,
        "type": msg_type,
        "serialization_format": serialization_format,
    }
    if hasattr(rosbag2_py_mod.TopicMetadata, "id"):
        kwargs["id"] = 0
    try:
        return rosbag2_py_mod.TopicMetadata(**kwargs)
    except TypeError:
        kwargs.pop("id", None)
        return rosbag2_py_mod.TopicMetadata(**kwargs)


def write_bag(
    bin_files: Sequence[Path],
    timestamps_ns: Sequence[int],
    output: Path,
    topic: str,
    frame_id: str,
    strict_monotonic: bool = False,
    *,
    rosbag2_py_mod=None,
    writer_factory: Optional[Callable[[], object]] = None,
    serializer: Optional[Callable[[object], bytes]] = None,
    message_builder: Optional[Callable[[str, int, np.ndarray], object]] = None,
) -> Dict[str, List[int]]:
    """Write a standard ROS 2 rosbag2 MCAP directory preserving exact timestamps."""
    bin_list = list(bin_files)
    if not bin_list:
        raise FileNotFoundError("No .bin files provided for bag export")

    if len(timestamps_ns) != len(bin_list):
        raise ValueError(
            f"Timestamp count ({len(timestamps_ns)}) does not match .bin count ({len(bin_list)})"
        )

    report = inspect_timestamps_ns(timestamps_ns)
    if report["invalid_indices"]:
        raise ValueError(
            f"Invalid negative timestamps at indices: {report['invalid_indices']}"
        )
    if report["duplicate_indices"]:
        print(
            f"Warning: duplicate timestamps detected at indices "
            f"{report['duplicate_indices']}; preserving original timestamps unchanged."
        )
    if report["decreasing_indices"]:
        print(
            f"Warning: decreasing timestamps detected at indices "
            f"{report['decreasing_indices']}; preserving original timestamps unchanged."
        )
    if strict_monotonic and (report["duplicate_indices"] or report["decreasing_indices"]):
        raise ValueError(
            "Timestamps are not strictly increasing "
            f"(duplicates={report['duplicate_indices']}, "
            f"decreasing={report['decreasing_indices']})."
        )

    if output.exists():
        raise FileExistsError(
            f"Output bag path already exists: {output}. "
            "Choose a new directory to avoid overwriting existing data."
        )

    use_real_ros2 = (
        rosbag2_py_mod is None
        and writer_factory is None
        and serializer is None
        and message_builder is None
    )
    if use_real_ros2:
        _require_ros2()
        rosbag2_py_mod = rosbag2_py
        serializer = serialize_message

    if rosbag2_py_mod is None:
        raise RuntimeError("rosbag2_py module is required")
    if serializer is None:
        raise RuntimeError("Message serializer is required")

    if message_builder is None:
        def _default_builder(fid: str, ts_ns: int, pts: np.ndarray):
            header = Header()
            header.frame_id = fid
            header.stamp = to_ros_time(ts_ns)
            return create_cloud_xyzit(header, pts)
        message_builder = _default_builder

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = writer_factory() if writer_factory is not None else rosbag2_py_mod.SequentialWriter()

    storage_options = rosbag2_py_mod.StorageOptions(uri=str(output), storage_id="mcap")
    converter_options = rosbag2_py_mod.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    writer.open(storage_options, converter_options)

    try:
        topic_meta = create_topic_metadata(
            rosbag2_py_mod,
            topic=topic,
            msg_type="sensor_msgs/msg/PointCloud2",
            serialization_format="cdr",
        )
        writer.create_topic(topic_meta)

        for idx, (ts_ns, bin_path) in enumerate(zip(timestamps_ns, bin_list)):
            pts = load_point_cloud(bin_path)
            msg = message_builder(frame_id, int(ts_ns), pts)
            raw = serializer(msg)
            writer.write(topic, raw, int(ts_ns))
            if (idx + 1) % 100 == 0:
                print(f"Wrote {idx + 1} / {len(bin_list)} frames")
    finally:
        if hasattr(writer, "close"):
            writer.close()

    if use_real_ros2 and not (output / "metadata.yaml").exists():
        raise RuntimeError(
            f"rosbag2 export finished without generating {output / 'metadata.yaml'}"
        )

    print(f"Done. rosbag2 MCAP directory written to {output}")
    return report


def extract_frame_id(path: Path) -> Optional[int]:
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1)) if m else None


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert LiDAR .bin files + timestamps CSV to a rosbag2 MCAP directory"
    )
    parser.add_argument(
        "lidar_dir",
        type=Path,
        help="Directory containing .bin files and lidar_timestamps.csv",
    )
    parser.add_argument(
        "--timestamps",
        type=Path,
        default=None,
        help="Path to lidar_timestamps.csv (fallback to timestamp.csv if absent)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output rosbag2 directory (default: lidar_dir/lidar_bag; must not already exist)",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="/lidar/points",
        help="Topic name to write (default: /lidar/points)",
    )
    parser.add_argument(
        "--frame-id",
        type=str,
        default="lidar",
        help="Frame ID for PointCloud2 header (default: lidar)",
    )
    parser.add_argument(
        "--strict-monotonic",
        action="store_true",
        help="Fail instead of warning when duplicate or decreasing timestamps are found",
    )
    args = parser.parse_args(argv)

    if not args.lidar_dir.exists():
        raise FileNotFoundError(f"Directory not found: {args.lidar_dir}")

    ts_path = args.timestamps or (args.lidar_dir / "lidar_timestamps.csv")
    if not ts_path.exists():
        fallback = args.lidar_dir / "timestamp.csv"
        if fallback.exists():
            ts_path = fallback
    if not ts_path.exists():
        raise FileNotFoundError(f"Timestamp file not found: {ts_path}")

    ts_pairs = read_timestamps_ns(ts_path)
    ts_map: Dict[int, int] = {fid: ts_ns for fid, ts_ns in ts_pairs}

    matched_bins: List[Path] = []
    matched_ts_ns: List[int] = []
    for bin_path in sorted(args.lidar_dir.glob("*.bin")):
        fid = extract_frame_id(bin_path)
        if fid is None or fid not in ts_map:
            continue
        matched_bins.append(bin_path)
        matched_ts_ns.append(ts_map[fid])

    if not matched_bins:
        raise ValueError("No bin files matched frame IDs in timestamp CSV")

    output = args.output or (args.lidar_dir / "lidar_bag")
    write_bag(
        bin_files=matched_bins,
        timestamps_ns=matched_ts_ns,
        output=output,
        topic=args.topic,
        frame_id=args.frame_id,
        strict_monotonic=args.strict_monotonic,
    )


if __name__ == "__main__":
    main()
