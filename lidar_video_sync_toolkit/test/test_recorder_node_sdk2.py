"""Unit tests for lidar_video_sync_toolkit.recorder_node_sdk2."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import sys
import threading
import time
from typing import List

import numpy as np
import pytest

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from lidar_video_sync_toolkit import recorder_node_sdk2 as rec  # noqa: E402


@dataclass
class _FakeField:
    name: str
    offset: int
    datatype: int
    count: int = 1


@dataclass
class _FakeCloudMsg:
    fields: List[_FakeField]
    point_step: int
    data: bytes
    height: int = 1
    width: int = 0
    row_step: int = 0
    is_bigendian: bool = False


def _legacy_lidar_msg_to_numpy(msg, field_names=('x', 'y', 'z')):
    """Reference copy of the original struct.unpack_from loop for regression tests."""
    dt_map = {1: 'b', 2: 'B', 3: 'h', 4: 'H', 5: 'i', 6: 'I', 7: 'f', 8: 'd'}
    endian = '>' if msg.is_bigendian else '<'
    field_info = []
    for name in field_names:
        field = next((f for f in msg.fields if f.name == name), None)
        if field is None:
            raise ValueError(f'Field {name} not found')
        field_info.append((field.offset, endian + dt_map[field.datatype]))
    num_points = len(msg.data) // msg.point_step
    out = np.zeros((num_points, len(field_names)), dtype=np.float32)
    for i in range(num_points):
        chunk = msg.data[i * msg.point_step:(i + 1) * msg.point_step]
        for j, (offset, fmt) in enumerate(field_info):
            out[i, j] = float(struct.unpack_from(fmt, chunk, offset)[0])
    return out


def test_module_imports_without_unitree_sdk2_and_init_fails_cleanly(monkeypatch):
    # Ensure missing unitree_sdk2py raises RuntimeError instead of SystemExit.
    monkeypatch.setitem(sys.modules, "unitree_sdk2py", None)
    monkeypatch.setitem(sys.modules, "unitree_sdk2py.core.channel", None)
    monkeypatch.setitem(sys.modules, "unitree_sdk2py.b2.front_video.front_video_client", None)
    with pytest.raises(RuntimeError, match="unitree_sdk2py"):
        rec._load_unitree_sdk2()


def test_open_video_writer_fallback_and_failure(tmp_path: Path, monkeypatch):
    target = str(tmp_path / "front.mp4")

    class _FakeWriter:
        def __init__(self, opened: bool):
            self._opened = opened

        def isOpened(self) -> bool:
            return self._opened

        def release(self) -> None:
            pass

    attempts = []

    def _fallback_factory(filename, fourcc, fps, size):
        attempts.append(fourcc)
        return _FakeWriter(opened=(len(attempts) == 2))

    monkeypatch.setattr(rec.cv2, "VideoWriter", _fallback_factory)
    writer, codec = rec._open_video_writer(target, 20.0, 64, 48)
    assert codec == "mp4v" and writer.isOpened()

    def _fail_factory(filename, fourcc, fps, size):
        Path(filename).write_bytes(b"")
        return _FakeWriter(opened=False)

    monkeypatch.setattr(rec.cv2, "VideoWriter", _fail_factory)
    with pytest.raises(RuntimeError, match="avc1.*mp4v"):
        rec._open_video_writer(target, 20.0, 64, 48)
    assert not Path(target).exists()


def test_lidar_msg_to_numpy_matches_reference_loop():
    rng = np.random.default_rng(42)
    n = 256
    raw_pts = rng.normal(size=(n, 4)).astype(np.float32)
    # Mix padded point_step=24 with extra trailing bytes and multiple datatypes
    buf = bytearray(n * 24)
    for i in range(n):
        struct.pack_into("<fffH", buf, i * 24, *raw_pts[i, :3], i % 1000)
    fields = [
        _FakeField("x", 0, 7),
        _FakeField("y", 4, 7),
        _FakeField("z", 8, 7),
        _FakeField("intensity", 12, 4),  # UINT16
    ]
    msg = _FakeCloudMsg(fields=fields, point_step=24, data=bytes(buf), height=1, width=n, row_step=n * 24)

    expected = _legacy_lidar_msg_to_numpy(msg, ("x", "y", "z", "intensity"))
    actual = rec.lidar_msg_to_numpy(msg, ("x", "y", "z", "intensity"))
    assert actual.dtype == np.float32
    assert actual.shape == (n, 4)
    assert np.array_equal(actual, expected)


def test_lidar_msg_to_numpy_bigendian_and_organized_row_padding():
    # Organized 2x3 cloud with row_step > width * point_step
    height, width, point_step, row_step = 2, 3, 16, 64
    buf = bytearray(height * row_step)
    expected = []
    for r in range(height):
        for c in range(width):
            val = float(r * 10 + c)
            offset = r * row_step + c * point_step
            struct.pack_into(">fff f", buf, offset, val, val + 1.0, val + 2.0, val + 3.0)
            expected.append([val, val + 1.0, val + 2.0, val + 3.0])

    msg = _FakeCloudMsg(
        fields=[
            _FakeField("x", 0, 7),
            _FakeField("y", 4, 7),
            _FakeField("z", 8, 7),
            _FakeField("intensity", 12, 7),
        ],
        point_step=point_step,
        row_step=row_step,
        height=height,
        width=width,
        is_bigendian=True,
        data=bytes(buf),
    )
    actual = rec.lidar_msg_to_numpy(msg, ("x", "y", "z", "intensity"))
    assert actual.shape == (6, 4)
    assert np.array_equal(actual, np.asarray(expected, dtype=np.float32))


def test_lidar_msg_to_numpy_empty_and_validation_errors():
    fields = [_FakeField("x", 0, 7), _FakeField("y", 4, 7), _FakeField("z", 8, 7)]
    empty_msg = _FakeCloudMsg(fields=fields, point_step=12, data=b"", height=1, width=0)
    out = rec.lidar_msg_to_numpy(empty_msg, ("x", "y", "z"))
    assert out.shape == (0, 3) and out.dtype == np.float32

    with pytest.raises(ValueError, match="not found"):
        rec.lidar_msg_to_numpy(empty_msg, ("x", "missing"))

    bad_offset = _FakeCloudMsg(fields=[_FakeField("x", 10, 7)], point_step=12, data=b"")
    with pytest.raises(ValueError, match="exceeds point_step"):
        rec.lidar_msg_to_numpy(bad_offset, ("x",))


def test_lidar_msg_to_numpy_unified_buffer_validation():
    fields = [
        _FakeField("x", 0, 7),
        _FakeField("y", 4, 7),
        _FakeField("z", 8, 7),
        _FakeField("intensity", 12, 7),
    ]
    # height == 1 truncated buffer (declared 4 points = 64 bytes, only 48 bytes present)
    trunc_1d = _FakeCloudMsg(
        fields=fields, point_step=16, height=1, width=4, row_step=64, data=b"\x00" * 48
    )
    with pytest.raises(ValueError, match="buffer too short"):
        rec.lidar_msg_to_numpy(trunc_1d, ("x", "y", "z", "intensity"))

    # height == 1 invalid row_step < width * point_step
    bad_row_step = _FakeCloudMsg(
        fields=fields, point_step=16, height=1, width=4, row_step=32, data=b"\x00" * 64
    )
    with pytest.raises(ValueError, match="Invalid row_step"):
        rec.lidar_msg_to_numpy(bad_row_step, ("x", "y", "z", "intensity"))

    # height == 1 with row padding (row_step > width * point_step)
    pts = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
    padded_buf = bytearray(48)  # width=2 * point_step=16 = 32 bytes + 16 bytes padding
    padded_buf[:32] = pts.tobytes()
    padded_1d = _FakeCloudMsg(
        fields=fields, point_step=16, height=1, width=2, row_step=48, data=bytes(padded_buf)
    )
    out = rec.lidar_msg_to_numpy(padded_1d, ("x", "y", "z", "intensity"))
    assert np.array_equal(out, pts)

    # height > 1 truncated buffer
    trunc_2d = _FakeCloudMsg(
        fields=fields, point_step=16, height=2, width=2, row_step=48, data=b"\x00" * 80
    )
    with pytest.raises(ValueError, match="buffer too short"):
        rec.lidar_msg_to_numpy(trunc_2d, ("x", "y", "z", "intensity"))


def test_cleanup_race_boundary_releases_exactly_once():
    class _FakeLogger:
        def info(self, msg):
            pass

        def warn(self, msg):
            pass

    class _FakeWriter:
        def __init__(self):
            self.release_count = 0

        def release(self):
            self.release_count += 1

    class _FakeFile:
        def __init__(self):
            self.closed = False
            self.close_count = 0

        def close(self):
            self.closed = True
            self.close_count += 1

    writer = _FakeWriter()
    vts_file = _FakeFile()
    node = rec.LidarVideoRecorderSDK2.__new__(rec.LidarVideoRecorderSDK2)
    node.get_logger = lambda: _FakeLogger()
    node.video_writer = writer
    node.video_filename = "front.mp4"
    node.video_ts_file = vts_file
    node.lidar_ts_file = _FakeFile()
    node.video_ts_lock = threading.Lock()
    node.lidar_ts_lock = threading.Lock()
    node._cleanup_lock = threading.Lock()
    node._cleaned_up = False
    node._defer_video_resource_cleanup = False
    node.video_thread_running = True

    exited_during_check = threading.Event()

    def _worker_exiting_at_boundary():
        # Wait until cleanup() sets video_thread_running = False, then check
        # _defer_video_resource_cleanup — it MUST ALREADY be True before join() finishes.
        while node.video_thread_running:
            time.sleep(0.001)
        assert node._defer_video_resource_cleanup is True
        exited_during_check.set()
        node._release_video_resources()

    t = threading.Thread(target=_worker_exiting_at_boundary)
    t.start()
    node.video_thread = t

    node.cleanup(join_timeout=2.0)
    assert exited_during_check.is_set()
    assert writer.release_count == 1
    assert vts_file.close_count == 1
    assert node.video_writer is None
    assert node.video_ts_file is None
    assert node.lidar_ts_file is None


def test_cleanup_defers_release_when_capture_thread_alive_and_is_idempotent():
    class _FakeLogger:
        def __init__(self):
            self.messages = []

        def info(self, msg):
            self.messages.append(("info", msg))

        def warn(self, msg):
            self.messages.append(("warn", msg))

    class _FakeWriter:
        def __init__(self):
            self.released = 0

        def release(self):
            self.released += 1

    class _FakeFile:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    node = rec.LidarVideoRecorderSDK2.__new__(rec.LidarVideoRecorderSDK2)
    node.get_logger = lambda: _FakeLogger()
    node.video_writer = _FakeWriter()
    node.video_filename = "front.mp4"
    node.video_ts_file = _FakeFile()
    node.lidar_ts_file = _FakeFile()
    node.video_ts_lock = threading.Lock()
    node.lidar_ts_lock = threading.Lock()
    node._cleanup_lock = threading.Lock()
    node._cleaned_up = False
    node._defer_video_resource_cleanup = False
    node.video_thread_running = True

    release_evt = threading.Event()

    def _slow_worker():
        release_evt.wait(timeout=2.0)
        # Simulate capture thread finally block
        if node._defer_video_resource_cleanup:
            node._release_video_resources()

    t = threading.Thread(target=_slow_worker)
    t.start()
    node.video_thread = t

    # Timeout before thread stops: video resources must NOT be released by main thread
    node.cleanup(join_timeout=0.05)
    assert node._defer_video_resource_cleanup is True
    assert node.video_writer is not None
    assert node.video_ts_file is not None and not node.video_ts_file.closed
    assert node.lidar_ts_file is None  # lidar file closed immediately

    # Second call is a no-op
    node.cleanup(join_timeout=0.05)

    # Once worker exits, deferred cleanup releases video resources cleanly
    release_evt.set()
    t.join(timeout=2.0)
    assert node.video_writer is None
    assert node.video_ts_file is None


def test_video_timestamp_sampled_before_decode(tmp_path: Path, monkeypatch):
    events = []

    class _FakeStamp:
        def __init__(self, sec, nanosec):
            self.sec = sec
            self.nanosec = nanosec

    class _FakeClock:
        def now(self):
            events.append("clock_now")

            class _Now:
                def to_msg(self):
                    return _FakeStamp(1765600000, 123)

            return _Now()

    class _FakeClient:
        def __init__(self):
            self.calls = 0

        def GetImageSample(self):
            events.append("get_image_sample")
            self.calls += 1
            if self.calls == 1:
                return 0, b"\x00\x01"
            node.video_thread_running = False
            return 1, b""

    class _FakeWriter:
        def write(self, frame):
            events.append("writer_write")

        def release(self):
            pass

    class _FakeCSV:
        def __init__(self):
            self.rows = []

        def writerow(self, row):
            self.rows.append(row)

    class _FakeFile:
        closed = False

        def flush(self):
            pass

        def close(self):
            self.closed = True

    class _FakeLogger:
        def info(self, msg):
            pass

        def warn(self, msg):
            pass

        def error(self, msg):
            pass

    def _fake_imdecode(arr, flag):
        events.append("imdecode")
        return np.zeros((16, 16, 3), dtype=np.uint8)

    monkeypatch.setattr(rec.cv2, "imdecode", _fake_imdecode)

    node = rec.LidarVideoRecorderSDK2.__new__(rec.LidarVideoRecorderSDK2)
    node.video_fps = 10.0
    node.video_thread_running = True
    node.front_client = _FakeClient()
    node.get_clock = lambda: _FakeClock()
    node.get_logger = lambda: _FakeLogger()
    node.video_writer = _FakeWriter()
    node.video_filename = str(tmp_path / "front.mp4")
    node.video_ts_file = _FakeFile()
    node.video_ts_writer = _FakeCSV()
    node.video_ts_lock = threading.Lock()
    node._cleanup_lock = threading.Lock()
    node._defer_video_resource_cleanup = False
    node.video_count = 0
    node.video_last_log_time = None
    node.video_last_log_count = 0
    node.video_fps_log_period = 100.0

    node.video_capture_thread()
    assert events[:4] == ["get_image_sample", "clock_now", "imdecode", "writer_write"]
    assert node.video_ts_writer.rows == [[0, 1765600000, 123]]
