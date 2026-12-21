"""Unit tests for lidar_video_sync_toolkit.visualizer."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from lidar_video_sync_toolkit.visualizer import LidarVisualizer  # noqa: E402


def test_load_frame_valid_empty_and_malformed(tmp_path: Path):
    lidar_dir = tmp_path / "lidar"
    lidar_dir.mkdir()
    np.array([[1.0, 2.0, 3.0, 10.0], [4.0, 5.0, 6.0, 20.0]], dtype=np.float32).tofile(
        lidar_dir / "frame_000000.bin"
    )
    (lidar_dir / "frame_000001.bin").write_bytes(b"")
    np.zeros(7, dtype=np.float32).tofile(lidar_dir / "frame_000002.bin")

    vis = LidarVisualizer(str(tmp_path))
    f0 = vis.load_frame(0)
    assert f0.shape == (2, 4)

    f1 = vis.load_frame(1)
    assert f1.shape == (0, 4)

    with pytest.raises(ValueError, match="Malformed LiDAR binary"):
        vis.load_frame(2)


def test_colorize_points_all_modes_and_empty(tmp_path: Path):
    lidar_dir = tmp_path / "lidar"
    lidar_dir.mkdir()
    np.zeros((1, 4), dtype=np.float32).tofile(lidar_dir / "frame_000000.bin")

    vis = LidarVisualizer(str(tmp_path))
    empty = np.zeros((0, 4), dtype=np.float32)
    pts = np.array([[0.0, 0.0, 0.0, 1.0], [3.0, 4.0, 0.0, 5.0]], dtype=np.float32)

    for mode in ("intensity", "height", "distance"):
        vis.color_mode = mode
        assert vis.colorize_points(empty).shape == (0, 3)
        c = vis.colorize_points(pts)
        assert c.shape == (2, 3)
        assert np.all(np.isfinite(c))

    vis.color_mode = "invalid"
    with pytest.raises(ValueError, match="Unsupported color mode"):
        vis.colorize_points(pts)
