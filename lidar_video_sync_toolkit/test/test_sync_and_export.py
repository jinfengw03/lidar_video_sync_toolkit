"""Unit tests for lidar_video_sync_toolkit.sync_and_export."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from lidar_video_sync_toolkit import sync_and_export as se  # noqa: E402


def _make_dummy_video(path: Path, num_frames: int = 5, fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (64, 48))
    assert writer.isOpened(), "Test environment cannot open mp4v VideoWriter"
    for i in range(num_frames):
        frame = np.full((48, 64, 3), i * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _write_ts_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "sec", "nanosec"])
        for row in rows:
            w.writerow(row)


def test_read_timestamps_ns_preserves_nanoseconds(tmp_path: Path):
    p = tmp_path / "ts.csv"
    _write_ts_csv(p, [
        (0, 1765600000, 123456789),
        (1, 1765600000, 223456789),
        (2, 1765600001, 5),
    ])
    parsed = se.read_timestamps_ns(p)
    assert parsed == [
        (0, 1765600000 * 1_000_000_000 + 123456789),
        (1, 1765600000 * 1_000_000_000 + 223456789),
        (2, 1765600001 * 1_000_000_000 + 5),
    ]


def test_read_timestamps_ns_rejects_out_of_range_nanosec(tmp_path: Path):
    p = tmp_path / "bad.csv"
    _write_ts_csv(p, [(0, 1765600000, 1_000_000_000)])
    with pytest.raises(ValueError, match=r"line 2"):
        se.read_timestamps_ns(p)

    # Strict 2-column parsing must never fall back to frame_idx
    p2 = tmp_path / "bad2.csv"
    p2.write_text("frame_idx,ts\n0,invalid_ts\n")
    with pytest.raises(ValueError, match=r"line 2"):
        se.read_timestamps_ns(p2)

    # Malformed 3-column row after valid header must raise with line number
    p3 = tmp_path / "bad3.csv"
    p3.write_text("frame_idx,sec,nanosec\n0,1765600000,0\n1,oops,5\n")
    with pytest.raises(ValueError, match=r"line 3"):
        se.read_timestamps_ns(p3)

    # Reject >3 columns
    p4 = tmp_path / "bad4.csv"
    p4.write_text("0,1,2,3\n")
    with pytest.raises(ValueError, match=r"line 1.*expected 1, 2, or 3"):
        se.read_timestamps_ns(p4)


def test_resolve_video_timestamps_prefers_stem_and_falls_back(tmp_path: Path, capsys):
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    video_path = video_dir / "front.mp4"
    video_path.write_bytes(b"")

    with pytest.raises(FileNotFoundError):
        se.resolve_video_timestamps_path(video_dir, video_path)

    fallback = video_dir / "video_timestamps.csv"
    fallback.write_text("frame_idx,sec,nanosec\n")
    resolved, used_fallback = se.resolve_video_timestamps_path(video_dir, video_path)
    assert resolved == fallback
    assert used_fallback is True
    assert "falling back" in capsys.readouterr().out.lower()

    preferred = video_dir / "front_timestamps.csv"
    preferred.write_text("frame_idx,sec,nanosec\n")
    resolved2, used_fallback2 = se.resolve_video_timestamps_path(video_dir, video_path)
    assert resolved2 == preferred
    assert used_fallback2 is False

    explicit = tmp_path / "custom.csv"
    explicit.write_text("frame_idx,sec,nanosec\n")
    resolved3, used_fallback3 = se.resolve_video_timestamps_path(
        video_dir, video_path, explicit_path=explicit
    )
    assert resolved3 == explicit.resolve()
    assert used_fallback3 is False


def test_align_pairs_ns_modes_and_tolerance_boundary():
    base = 1765600000 * 1_000_000_000
    v_ts = [(0, base + 0), (1, base + 100_000_000), (2, base + 200_000_000)]
    l_ts = [(10, base + 50_000_000), (11, base + 150_000_001)]

    # Exact boundary: 50 ms matches idx 0->10, misses 1->11 (50_000_001 ns > 50_000_000 ns)
    pairs_v2l = se.align_pairs_ns(v_ts, l_ts, tolerance_ns=50_000_000, mode="video2lidar")
    assert pairs_v2l == [(0, 10, 50_000_000), (1, 10, -50_000_000), (2, 11, -49_999_999)]

    pairs_l2v = se.align_pairs_ns(v_ts, l_ts, tolerance_ns=50_000_000, mode="lidar2video")
    assert pairs_l2v == [(0, 10, 50_000_000), (2, 11, -49_999_999)]


def test_read_pairs_csv_filters_video_name(tmp_path: Path):
    p = tmp_path / "pairs.csv"
    p.write_text(
        "video_name,video_idx,lidar_idx,delta_s,video_png,lidar_bin\n"
        "front.mp4,0,2,0.012500,synced/v0.png,synced/l2.bin\n"
        "side.mp4,1,3,-0.020000,synced/v1.png,synced/l3.bin\n"
    )
    assert se.read_pairs_csv(p, expected_video_name="front.mp4") == [(0, 2, 0.0125)]


def test_cli_modes_output_semantics(tmp_path: Path, capsys):
    session = tmp_path / "session"
    video_path = session / "video" / "front.mp4"
    _make_dummy_video(video_path, num_frames=4, fps=10.0)
    base_sec = 1765600000
    _write_ts_csv(session / "video" / "video_timestamps.csv", [
        (0, base_sec, 0),
        (1, base_sec, 100_000_000),
        (2, base_sec, 200_000_000),
        (3, base_sec, 300_000_000),
    ])
    lidar_dir = session / "lidar"
    lidar_dir.mkdir(parents=True)
    _write_ts_csv(lidar_dir / "lidar_timestamps.csv", [
        (0, base_sec, 10_000_000),
        (1, base_sec, 110_000_000),
    ])
    for idx in (0, 1):
        np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32).tofile(
            lidar_dir / f"frame_{idx:06d}.bin"
        )

    # 1) --export-video-only: must NOT create synced/ or report CSV/frame dirs
    se.main(["--session", str(session), "--video", "front.mp4", "--export-video-only"])
    out = capsys.readouterr().out
    assert (session / "video" / "front_synced.mp4").exists()
    assert not (session / "synced").exists()
    assert "Pairs CSV:" not in out
    (session / "video" / "front_synced.mp4").unlink()

    # 2) Normal mode: creates pairs CSV, extracted PNGs, copied bins, and annotated video
    se.main(["--session", str(session), "--video", "front.mp4"])
    out = capsys.readouterr().out
    pairs_csv = session / "synced" / "pairs_front.csv"
    assert pairs_csv.exists()
    assert (session / "synced" / "video_frames_front" / "video_000000.png").exists()
    assert (session / "synced" / "lidar_frames" / "frame_000000.bin").exists()
    assert (session / "video" / "front_synced.mp4").exists()
    assert "Pairs CSV:" in out

    # 3) --pairs mode (without --export-video-only): must NOT rewrite CSV or extract PNGs
    external_pairs = tmp_path / "external_pairs.csv"
    external_pairs.write_text(pairs_csv.read_text())
    import shutil
    shutil.rmtree(session / "synced")
    (session / "video" / "front_synced.mp4").unlink()

    se.main(["--session", str(session), "--video", "front.mp4", "--pairs", str(external_pairs)])
    out = capsys.readouterr().out
    assert (session / "video" / "front_synced.mp4").exists()
    assert not (session / "synced").exists()
    assert "Pairs CSV:" not in out
    assert "Video frames dir:" not in out


def test_open_video_writer_fallback_and_failure(tmp_path: Path, monkeypatch):
    out_path = tmp_path / "out.mp4"

    class _FakeWriter:
        def __init__(self, opened: bool):
            self._opened = opened
            self.released = False

        def isOpened(self) -> bool:
            return self._opened

        def release(self) -> None:
            self.released = True

    calls = []

    def _fake_factory(path, fourcc, fps, size):
        calls.append(fourcc)
        return _FakeWriter(opened=(len(calls) == 2))

    monkeypatch.setattr(se.cv2, "VideoWriter", _fake_factory)
    w = se.open_video_writer(out_path, 10.0, 64, 48)
    assert isinstance(w, _FakeWriter) and w.isOpened()
    assert len(calls) == 2

    def _always_fail(path, fourcc, fps, size):
        Path(path).write_bytes(b"")
        return _FakeWriter(opened=False)

    monkeypatch.setattr(se.cv2, "VideoWriter", _always_fail)
    with pytest.raises(RuntimeError, match="avc1.*mp4v"):
        se.open_video_writer(out_path, 10.0, 64, 48)
    assert not out_path.exists()
