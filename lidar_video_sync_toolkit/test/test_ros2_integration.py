"""ROS 2 integration tests (skipped automatically when ROS 2 / rosbag2_py are absent)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

_HAS_ROS2 = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("rclpy", "rosbag2_py", "sensor_msgs", "std_msgs", "builtin_interfaces")
)


@pytest.mark.skipif(not _HAS_ROS2, reason="ROS 2 + rosbag2_py environment not installed")
def test_rosbag2_mcap_round_trip(tmp_path: Path):
    from rclpy.serialization import deserialize_message
    import rosbag2_py
    from sensor_msgs.msg import PointCloud2, PointField

    from lidar_video_sync_toolkit import bag_lidar_from_bins as bag

    lidar_dir = tmp_path / "lidar"
    lidar_dir.mkdir()
    pts0 = np.array([[1.0, 2.0, 3.0, 0.5], [4.0, 5.0, 6.0, 1.0]], dtype=np.float32)
    pts1 = np.array([[-1.5, 0.25, 2.0, 10.0], [3.0, -4.0, 0.0, 20.0], [0.0, 0.0, 1.0, 3.0]], dtype=np.float32)
    pts0.tofile(lidar_dir / "frame_000000.bin")
    pts1.tofile(lidar_dir / "frame_000001.bin")

    expected_pts = [pts0, pts1]
    expected_ts_ns = [1765600123_987654321, 1765600124_087654321]
    out_bag = tmp_path / "lidar_bag"

    bag.write_bag(
        bin_files=[lidar_dir / "frame_000000.bin", lidar_dir / "frame_000001.bin"],
        timestamps_ns=expected_ts_ns,
        output=out_bag,
        topic="/lidar/points",
        frame_id="lidar",
    )

    assert (out_bag / "metadata.yaml").exists()
    assert list(out_bag.glob("*.mcap"))

    # Full SequentialReader + deserialize_message round-trip verification.
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=str(out_bag), storage_id="mcap")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader.open(storage_options, converter_options)

    records = []
    while reader.has_next():
        topic, raw_data, record_ts_ns = reader.read_next()
        records.append((topic, raw_data, record_ts_ns))

    assert len(records) == 2
    for (topic, raw_data, record_ts_ns), pts_exp, ts_exp in zip(
        records, expected_pts, expected_ts_ns
    ):
        assert topic == "/lidar/points"
        assert record_ts_ns == ts_exp

        msg = deserialize_message(raw_data, PointCloud2)
        assert msg.header.frame_id == "lidar"
        exp_sec, exp_nsec = divmod(ts_exp, 1_000_000_000)
        assert msg.header.stamp.sec == exp_sec
        assert msg.header.stamp.nanosec == exp_nsec

        assert [(f.name, f.offset, f.datatype, f.count) for f in msg.fields] == [
            ("x", 0, PointField.FLOAT32, 1),
            ("y", 4, PointField.FLOAT32, 1),
            ("z", 8, PointField.FLOAT32, 1),
            ("intensity", 12, PointField.FLOAT32, 1),
        ]
        assert msg.height == 1
        assert msg.width == pts_exp.shape[0]
        assert msg.point_step == 16
        assert msg.row_step == 16 * pts_exp.shape[0]
        assert msg.is_bigendian is False
        decoded = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(-1, 4)
        assert np.array_equal(decoded, pts_exp)

    if shutil.which("ros2") is not None:
        info = subprocess.run(
            ["ros2", "bag", "info", str(out_bag), "--storage", "mcap"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "/lidar/points" in info.stdout
        assert "sensor_msgs/msg/PointCloud2" in info.stdout
        assert "Messages:             2" in info.stdout or "Count: 2" in info.stdout

        play = subprocess.run(
            ["ros2", "bag", "play", str(out_bag), "--storage", "mcap", "--rate", "10.0"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert play.returncode == 0
