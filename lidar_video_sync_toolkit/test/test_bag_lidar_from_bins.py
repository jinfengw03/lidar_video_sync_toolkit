"""Unit tests for lidar_video_sync_toolkit.bag_lidar_from_bins."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from lidar_video_sync_toolkit import bag_lidar_from_bins as bag  # noqa: E402


def test_exact_integer_nanosecond_round_trip(tmp_path: Path):
    # Unix timestamp where float64 loses ~200+ ns precision!
    sec = 1765600123
    nsec = 987654321
    csv_path = tmp_path / "lidar_timestamps.csv"
    csv_path.write_text(f"frame_id,sec,nanosec\n0,{sec},{nsec}\n1,{sec + 1},7\n")

    parsed = bag.read_timestamps_ns(csv_path)
    assert parsed == [
        (0, sec * 1_000_000_000 + nsec),
        (1, (sec + 1) * 1_000_000_000 + 7),
    ]
    assert bag.stamp_ns_to_sec_nsec(parsed[0][1]) == (sec, nsec)
    assert bag.stamp_ns_to_sec_nsec(parsed[1][1]) == (sec + 1, 7)

    # Confirm float64 would have lost precision here
    assert int((float(sec + nsec * 1e-9) - sec) * 1e9) != nsec


def test_decimal_second_parsing_exact():
    assert bag.decimal_seconds_to_ns("1765600123.987654321") == 1765600123_987654321


def test_inspect_timestamps_detects_duplicates_decreasing_and_invalid():
    report = bag.inspect_timestamps_ns([100, 100, 90, 120, -5])
    assert report["duplicate_indices"] == [1]
    assert report["decreasing_indices"] == [2, 4]
    assert report["invalid_indices"] == [4]

    # Non-adjacent duplicate must also be detected globally
    report_global = bag.inspect_timestamps_ns([100, 200, 100, 300, 200])
    assert report_global["duplicate_indices"] == [2, 4]
    assert report_global["decreasing_indices"] == [2, 4]
    assert report_global["invalid_indices"] == []


def test_write_bag_preserves_timestamps_with_mock_rosbag2(tmp_path: Path, capsys):
    bin0 = tmp_path / "frame_000000.bin"
    bin1 = tmp_path / "frame_000001.bin"
    bin2 = tmp_path / "frame_000002.bin"
    for p in (bin0, bin1, bin2):
        np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32).tofile(p)

    ts_list = [1765600123_987654321, 1765600123_987654321, 1765600123_987654300]
    recorded = {"opened": None, "topics": [], "writes": [], "closed": False}

    class _FakeTopicMetadata:
        id = 0  # simulates Jazzy+ API

        def __init__(self, id, name, type, serialization_format):
            self.id = id
            self.name = name
            self.type = type
            self.serialization_format = serialization_format

    class _FakeWriter:
        def open(self, storage_opts, converter_opts):
            recorded["opened"] = (storage_opts, converter_opts)

        def create_topic(self, meta):
            recorded["topics"].append(meta)

        def write(self, topic, raw, ts_ns):
            recorded["writes"].append((topic, raw, ts_ns))

        def close(self):
            recorded["closed"] = True

    fake_rosbag2 = SimpleNamespace(
        TopicMetadata=_FakeTopicMetadata,
        StorageOptions=lambda uri, storage_id: SimpleNamespace(uri=uri, storage_id=storage_id),
        ConverterOptions=lambda input_serialization_format, output_serialization_format: SimpleNamespace(
            input_fmt=input_serialization_format, output_fmt=output_serialization_format
        ),
        SequentialWriter=_FakeWriter,
    )

    out_dir = tmp_path / "out_bag"
    report = bag.write_bag(
        bin_files=[bin0, bin1, bin2],
        timestamps_ns=ts_list,
        output=out_dir,
        topic="/lidar/points",
        frame_id="lidar",
        rosbag2_py_mod=fake_rosbag2,
        serializer=lambda msg: msg["payload"],
        message_builder=lambda fid, ts, pts: {"fid": fid, "ts": ts, "payload": pts.tobytes()},
    )
    out = capsys.readouterr().out
    assert "duplicate" in out.lower()
    assert "decreasing" in out.lower()
    assert report["duplicate_indices"] == [1]
    assert report["decreasing_indices"] == [2]
    assert recorded["opened"][0].storage_id == "mcap"
    assert recorded["topics"][0].type == "sensor_msgs/msg/PointCloud2"
    # Timestamps are preserved VERBATIM (no silent make_monotonic mutation)
    assert [w[2] for w in recorded["writes"]] == ts_list
    assert recorded["closed"] is True

    # Strict mode rejects non-monotonic timestamps
    with pytest.raises(ValueError, match="not strictly increasing"):
        bag.write_bag(
            bin_files=[bin0, bin1, bin2],
            timestamps_ns=ts_list,
            output=tmp_path / "strict_bag",
            topic="/lidar/points",
            frame_id="lidar",
            strict_monotonic=True,
            rosbag2_py_mod=fake_rosbag2,
            serializer=lambda msg: b"",
            message_builder=lambda fid, ts, pts: None,
        )

    # Refuse to overwrite existing output path
    out_dir.mkdir()
    with pytest.raises(FileExistsError):
        bag.write_bag(
            bin_files=[bin0],
            timestamps_ns=[ts_list[0]],
            output=out_dir,
            topic="/lidar/points",
            frame_id="lidar",
            rosbag2_py_mod=fake_rosbag2,
            serializer=lambda msg: b"",
            message_builder=lambda fid, ts, pts: None,
        )
