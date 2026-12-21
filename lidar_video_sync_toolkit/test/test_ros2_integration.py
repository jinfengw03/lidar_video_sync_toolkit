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
    from lidar_video_sync_toolkit import bag_lidar_from_bins as bag

    lidar_dir = tmp_path / "lidar"
    lidar_dir.mkdir()
    pts = np.array([[1.0, 2.0, 3.0, 0.5], [4.0, 5.0, 6.0, 1.0]], dtype=np.float32)
    pts.tofile(lidar_dir / "frame_000000.bin")
    pts.tofile(lidar_dir / "frame_000001.bin")

    ts0_ns = 1765600123_987654321
    ts1_ns = 1765600124_087654321
    out_bag = tmp_path / "lidar_bag"

    bag.write_bag(
        bin_files=[lidar_dir / "frame_000000.bin", lidar_dir / "frame_000001.bin"],
        timestamps_ns=[ts0_ns, ts1_ns],
        output=out_bag,
        topic="/lidar/points",
        frame_id="lidar",
    )

    assert (out_bag / "metadata.yaml").exists()
    assert list(out_bag.glob("*.mcap"))

    if shutil.which("ros2") is not None:
        info = subprocess.run(
            ["ros2", "bag", "info", str(out_bag), "--storage", "mcap"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "/lidar/points" in info.stdout
        assert "sensor_msgs/msg/PointCloud2" in info.stdout
