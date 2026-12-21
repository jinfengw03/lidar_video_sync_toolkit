"""Unit tests for lidar_video_sync_toolkit.play_lidar_rviz."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from lidar_video_sync_toolkit import play_lidar_rviz as plr  # noqa: E402


def test_read_timestamps_preserves_nanoseconds_within_same_second(tmp_path: Path):
    csv_path = tmp_path / "lidar_timestamps.csv"
    csv_path.write_text(
        "frame_idx,sec,nanosec\n"
        "0,1765600000,100000000\n"
        "1,1765600000,200000000\n"
        "2,1765600000,300000000\n"
        "3,1765600000,400000000\n"
    )
    ts_ns = plr.read_timestamps_ns(csv_path)
    assert ts_ns == [
        1765600000 * 1_000_000_000 + 100_000_000,
        1765600000 * 1_000_000_000 + 200_000_000,
        1765600000 * 1_000_000_000 + 300_000_000,
        1765600000 * 1_000_000_000 + 400_000_000,
    ]
    ts_s = plr.read_timestamps(csv_path)
    assert ts_s == sorted(ts_s)
    assert len(set(ts_s)) == 4
    assert plr.estimate_fps(ts_s) == pytest.approx(10.0, rel=1e-4)


def test_read_timestamps_legacy_formats(tmp_path: Path):
    one_col = tmp_path / "one.csv"
    one_col.write_text("timestamp\n10.0\n10.1\n10.2\n")
    assert plr.read_timestamps(one_col) == pytest.approx([10.0, 10.1, 10.2])

    two_col = tmp_path / "two.csv"
    two_col.write_text("frame_idx,ts\n0,100.25\n1,100.50\n")
    assert plr.read_timestamps(two_col) == pytest.approx([100.25, 100.50])


def test_read_timestamps_strict_validation_with_line_numbers(tmp_path: Path):
    # Two-column row with invalid timestamp must NOT fall back to frame_idx (0)
    bad_two_col = tmp_path / "bad_two.csv"
    bad_two_col.write_text("frame_idx,ts\n0,not_a_number\n")
    with pytest.raises(ValueError, match=r"line 2"):
        plr.read_timestamps_ns(bad_two_col)

    # Second header-like row after line 1 must fail with line number
    bad_three_col = tmp_path / "bad_three.csv"
    bad_three_col.write_text(
        "frame_idx,sec,nanosec\n"
        "0,1765600000,100\n"
        "1,bad,200\n"
    )
    with pytest.raises(ValueError, match=r"line 3"):
        plr.read_timestamps_ns(bad_three_col)

    # Out-of-range nanosec includes line number
    bad_nsec = tmp_path / "bad_nsec.csv"
    bad_nsec.write_text("frame_idx,sec,nanosec\n0,1765600000,1000000000\n")
    with pytest.raises(ValueError, match=r"line 2"):
        plr.read_timestamps_ns(bad_nsec)

    # Too many columns
    too_many = tmp_path / "too_many.csv"
    too_many.write_text("0,1,2,3\n")
    with pytest.raises(ValueError, match=r"line 1.*expected 1, 2, or 3"):
        plr.read_timestamps_ns(too_many)


def test_normalize_time_units():
    ms = [1765600000000.0, 1765600000100.0, 1765600000200.0]
    assert plr.normalize_time_units(ms) == pytest.approx([1765600000.0, 1765600000.1, 1765600000.2])

    ns = [1765600000_000_000_000, 1765600000_100_000_000]
    assert plr.normalize_time_units(ns) == pytest.approx([1765600000.0, 1765600000.1])


def test_read_pairs_resolves_relative_paths(tmp_path: Path):
    session = tmp_path / "session"
    synced = session / "synced"
    lidar_frames = synced / "lidar_frames"
    lidar_frames.mkdir(parents=True)
    bin_file = lidar_frames / "frame_000001.bin"
    bin_file.write_bytes(np.zeros((2, 4), dtype=np.float32).tobytes())

    pairs = synced / "pairs_front.csv"
    pairs.write_text(
        "video_name,video_idx,lidar_idx,delta_s,video_png,lidar_bin\n"
        "front.mp4,0,1,0.01,synced/video_frames_front/video_000000.png,synced/lidar_frames/frame_000001.bin\n"
    )
    resolved = plr.read_pairs(pairs)
    assert resolved == [bin_file]


def test_load_point_cloud_empty_and_malformed(tmp_path: Path):
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    arr = plr.load_point_cloud(empty)
    assert arr.shape == (0, 4)

    bad = tmp_path / "bad.bin"
    bad.write_bytes(np.zeros(5, dtype=np.float32).tobytes())
    with pytest.raises(ValueError, match="not divisible by 4"):
        plr.load_point_cloud(bad)


def test_pairs_mode_does_not_require_lidar_dir(tmp_path: Path):
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("video_name,video_idx,lidar_idx,delta_s,video_png,lidar_bin\n")
    # Without ROS 2 installed, main() should pass arg validation and hit _require_ros2()
    # (NOT FileNotFoundError on a hardcoded lidar_dir).
    with pytest.raises(RuntimeError, match="ROS 2"):
        plr.main(["--pairs", str(pairs)])

    # Without --pairs and without lidar_dir, argparse must error out cleanly.
    with pytest.raises(SystemExit):
        plr.main([])
