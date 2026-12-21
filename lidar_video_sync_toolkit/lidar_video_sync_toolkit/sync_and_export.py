#!/usr/bin/env python3
"""
Post-process a recording session to align LiDAR frames with video frames.

Output modes:
- Normal mode (default):
    - session/synced/pairs_<video_stem>.csv
    - session/synced/video_frames_<video_stem>/video_XXXXXX.png
    - session/synced/lidar_frames/frame_XXXXXX.bin
    - session/video/<video_stem>_synced.mp4
- --pairs mode:
    - Reuses supplied pairs CSV; writes only session/video/<video_stem>_synced.mp4
- --export-video-only mode (without --pairs):
    - Matches timestamps normally; writes only session/video/<video_stem>_synced.mp4

Usage example:
    ros2 run lidar_video_sync_toolkit sync_and_export \
        --session /path/to/session --video front.mp4 --tolerance 0.05
"""
from __future__ import annotations

import argparse
import bisect
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
import re
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

import cv2

NS_PER_SEC = 1_000_000_000
_NS_DECIMAL = Decimal(NS_PER_SEC)


def _decimal_seconds_to_ns(raw_value: str) -> int:
    try:
        dec = Decimal(raw_value.strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal timestamp: {raw_value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite timestamp: {raw_value!r}")
    return int((dec * _NS_DECIMAL).to_integral_value(rounding=ROUND_HALF_UP))


_HEADER_CELL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_ .\-/]*$")


def _is_header_row(row: Sequence[str]) -> bool:
    """Return True only when every non-empty cell looks like a column header."""
    non_empty = [cell.strip() for cell in row if cell.strip()]
    return bool(non_empty) and all(_HEADER_CELL_RE.match(cell) for cell in non_empty)


def read_timestamps_ns(csv_path: Path) -> List[Tuple[int, int]]:
    """Read timestamp CSV strictly into ``(frame_idx, timestamp_ns)`` tuples.

    Supported formats (optional single textual header on the first non-empty line):
      - 3 columns: ``frame_idx,sec,nanosec`` (exact integer arithmetic)
      - 2 columns: ``frame_idx,timestamp_sec`` (strictly parses column 2; never falls back to frame_idx)
      - 1 column: ``timestamp_sec``
    """
    ts: List[Tuple[int, int]] = []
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
                    idx = int(row[0].strip())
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
                ts.append((idx, sec * NS_PER_SEC + nsec))
            elif len(row) == 2:
                try:
                    idx = int(row[0].strip())
                except ValueError as exc:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: invalid frame_idx in 2-column row {row!r}"
                    ) from exc
                try:
                    value_ns = _decimal_seconds_to_ns(row[1])
                except ValueError as exc:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: invalid timestamp in column 2: {row[1]!r}"
                    ) from exc
                if value_ns < 0:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: negative timestamp {row[1]!r}"
                    )
                ts.append((idx, value_ns))
            elif len(row) == 1:
                try:
                    value_ns = _decimal_seconds_to_ns(row[0])
                except ValueError as exc:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: invalid timestamp {row[0]!r}"
                    ) from exc
                if value_ns < 0:
                    raise ValueError(
                        f"{csv_path}: line {line_no}: negative timestamp {row[0]!r}"
                    )
                ts.append((len(ts), value_ns))
            else:
                raise ValueError(
                    f"{csv_path}: line {line_no}: expected 1, 2, or 3 columns, got {len(row)}: {row!r}"
                )
    return ts


def read_timestamps(csv_path: Path) -> List[Tuple[int, float]]:
    """Read timestamp CSV into ``(frame_idx, timestamp_s)`` tuples."""
    return [(idx, ns / NS_PER_SEC) for idx, ns in read_timestamps_ns(csv_path)]


def resolve_video_timestamps_path(
    video_dir: Path,
    video_path: Path,
    explicit_path: Optional[Path] = None,
) -> Tuple[Path, bool]:
    """Resolve the video timestamps CSV path.

    Returns ``(path, used_fallback)``. Priority:
      1. Explicit ``--video-timestamps`` path (must exist).
      2. ``video/<video_stem>_timestamps.csv``.
      3. Legacy recorder output ``video/video_timestamps.csv`` (with warning).
    """
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Video timestamps CSV not found: {resolved}")
        return resolved, False

    preferred = video_dir / f"{video_path.stem}_timestamps.csv"
    if preferred.exists():
        return preferred, False

    fallback = video_dir / "video_timestamps.csv"
    if fallback.exists():
        print(
            f"Warning: {preferred} not found; falling back to recorder default {fallback}"
        )
        return fallback, True

    raise FileNotFoundError(
        f"Missing video timestamps CSV. Checked: {preferred} and {fallback}"
    )


def read_pairs_csv(
    pairs_path: Path,
    expected_video_name: Optional[str] = None,
) -> List[Tuple[int, int, float]]:
    pairs: List[Tuple[int, int, float]] = []
    with pairs_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        # Expected: video_name, video_idx, lidar_idx, delta_s, video_png, lidar_bin
        col_video = col_vid_idx = col_lid_idx = col_delta = None
        if header:
            lowered = [h.strip().lower() for h in header]
            for i, name in enumerate(lowered):
                if name == "video_name":
                    col_video = i
                elif name == "video_idx":
                    col_vid_idx = i
                elif name == "lidar_idx":
                    col_lid_idx = i
                elif name == "delta_s":
                    col_delta = i
        for row in reader:
            try:
                if col_vid_idx is None or col_lid_idx is None:
                    continue
                if col_video is not None and expected_video_name is not None:
                    if row[col_video] != expected_video_name:
                        continue
                vid_idx = int(row[col_vid_idx])
                lid_idx = int(row[col_lid_idx])
                delta = (
                    float(row[col_delta])
                    if col_delta is not None and col_delta < len(row)
                    else 0.0
                )
                pairs.append((vid_idx, lid_idx, delta))
            except (ValueError, IndexError):
                continue
    return pairs


def align_pairs_ns(
    video_ts_ns: List[Tuple[int, int]],
    lidar_ts_ns: List[Tuple[int, int]],
    tolerance_ns: int,
    mode: str = "video2lidar",
) -> List[Tuple[int, int, int]]:
    """Align integer-nanosecond timestamps within ``tolerance_ns``.

    Returns ``(video_idx, lidar_idx, delta_ns)`` where ``delta_ns = lidar_ns - video_ns``.
    """
    if tolerance_ns < 0:
        raise ValueError(f"tolerance_ns must be non-negative, got {tolerance_ns}")
    if not video_ts_ns or not lidar_ts_ns:
        return []

    v_sorted = sorted(video_ts_ns, key=lambda x: x[1])
    l_sorted = sorted(lidar_ts_ns, key=lambda x: x[1])
    pairs: List[Tuple[int, int, int]] = []

    if mode == "video2lidar":
        lidar_times = [t for _, t in l_sorted]
        for vid_idx, vtime in v_sorted:
            pos = bisect.bisect_left(lidar_times, vtime)
            candidates = [c for c in (pos - 1, pos, pos + 1) if 0 <= c < len(l_sorted)]
            if not candidates:
                continue
            best = min(candidates, key=lambda k: abs(l_sorted[k][1] - vtime))
            delta_ns = l_sorted[best][1] - vtime
            if abs(delta_ns) <= tolerance_ns:
                lid_idx, _ = l_sorted[best]
                pairs.append((vid_idx, lid_idx, delta_ns))
    elif mode == "lidar2video":
        video_times = [t for _, t in v_sorted]
        for lid_idx, ltime in l_sorted:
            pos = bisect.bisect_left(video_times, ltime)
            candidates = [c for c in (pos - 1, pos, pos + 1) if 0 <= c < len(v_sorted)]
            if not candidates:
                continue
            best = min(candidates, key=lambda k: abs(v_sorted[k][1] - ltime))
            delta_ns = ltime - v_sorted[best][1]
            if abs(delta_ns) <= tolerance_ns:
                vid_idx, _ = v_sorted[best]
                pairs.append((vid_idx, lid_idx, delta_ns))
    else:
        raise ValueError(f"Unknown match mode: {mode}")

    return pairs


def align_pairs(
    video_ts: List[Tuple[int, float]],
    lidar_ts: List[Tuple[int, float]],
    tolerance: float,
    mode: str = "video2lidar",
) -> List[Tuple[int, int, float]]:
    """Return pairs ``(video_idx, lidar_idx, delta_s)`` within ``tolerance`` seconds.

    mode:
      - ``"video2lidar"``: each video frame picks nearest LiDAR (LiDAR may be reused).
      - ``"lidar2video"``: each LiDAR frame picks nearest video (video may be reused).
    Delta is signed (``lidar_time - video_time``).
    """
    if tolerance < 0:
        raise ValueError(f"tolerance must be non-negative, got {tolerance}")
    if not video_ts or not lidar_ts:
        return []

    v_ns = [(idx, int((Decimal(str(t)) * _NS_DECIMAL).to_integral_value(rounding=ROUND_HALF_UP))) for idx, t in video_ts]
    l_ns = [(idx, int((Decimal(str(t)) * _NS_DECIMAL).to_integral_value(rounding=ROUND_HALF_UP))) for idx, t in lidar_ts]
    tol_ns = int((Decimal(str(tolerance)) * _NS_DECIMAL).to_integral_value(rounding=ROUND_HALF_UP))
    return [(v, l, d / NS_PER_SEC) for v, l, d in align_pairs_ns(v_ns, l_ns, tol_ns, mode=mode)]


def describe_gaps(video_ts: List[Tuple[int, float]], lidar_ts: List[Tuple[int, float]]):
    if not video_ts or not lidar_ts:
        return {
            "video_count": len(video_ts),
            "lidar_count": len(lidar_ts),
            "min_abs_delta": None,
            "max_abs_delta": None,
        }

    lidar_times_sorted = sorted(t for _, t in lidar_ts)
    deltas: List[float] = []
    j = 0
    for _, vtime in sorted(video_ts, key=lambda x: x[1]):
        while j + 1 < len(lidar_times_sorted) and lidar_times_sorted[j + 1] <= vtime:
            j += 1
        candidates = [lidar_times_sorted[j]]
        if j + 1 < len(lidar_times_sorted):
            candidates.append(lidar_times_sorted[j + 1])
        deltas.append(min(abs(vtime - c) for c in candidates))

    return {
        "video_count": len(video_ts),
        "lidar_count": len(lidar_ts),
        "min_abs_delta": min(deltas) if deltas else None,
        "max_abs_delta": max(deltas) if deltas else None,
    }


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def open_video_writer(out_path: Path, fps_out: float, width: int, height: int) -> cv2.VideoWriter:
    """Open an MP4 writer preferring H.264 (``avc1``) with ``mp4v`` fallback."""
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions ({width}x{height}) for {out_path}")

    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_out, (width, height))
        if writer.isOpened():
            if codec != "avc1":
                print("Warning: avc1 not available, falling back to mp4v")
            return writer
        writer.release()

    if out_path.exists() and out_path.stat().st_size == 0:
        out_path.unlink()
    raise RuntimeError(
        f"Failed to open VideoWriter for {out_path} with both 'avc1' and 'mp4v' codecs."
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Sync LiDAR and video frames")
    parser.add_argument(
        "--session",
        required=True,
        help="Session directory containing video/ and lidar/",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Max allowed time diff in seconds (default 0.05s)",
    )
    parser.add_argument(
        "--video",
        default="front.mp4",
        help="Video filename inside session/video/",
    )
    parser.add_argument(
        "--video-timestamps",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to video timestamps CSV. Defaults to "
            "video/<video_stem>_timestamps.csv, falling back to video/video_timestamps.csv."
        ),
    )
    parser.add_argument(
        "--match-mode",
        choices=["video2lidar", "lidar2video"],
        default="video2lidar",
        help=(
            "video2lidar: each video frame picks nearest LiDAR (reuse allowed); "
            "lidar2video: each LiDAR picks nearest video (reuse allowed)"
        ),
    )
    parser.add_argument(
        "--export-video-only",
        action="store_true",
        help="Only write the synced video; skip writing pairs CSV and copying/extracting frames",
    )
    parser.add_argument(
        "--video-fps-out",
        type=float,
        default=None,
        help="Override output video FPS (default: source FPS or 10.0 fallback)",
    )
    parser.add_argument(
        "--pairs",
        type=Path,
        default=None,
        help="Path to existing pairs CSV; if set, skip matching and export only the annotated video",
    )
    args = parser.parse_args(argv)

    session_dir = Path(args.session).expanduser().resolve()
    video_dir = session_dir / "video"
    lidar_dir = session_dir / "lidar"
    video_path = video_dir / args.video
    lts_path = lidar_dir / "lidar_timestamps.csv"

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    write_assets = (not args.export_video_only) and (args.pairs is None)

    if args.pairs is not None:
        pairs_input = args.pairs.expanduser().resolve()
        if not pairs_input.exists():
            raise FileNotFoundError(f"Pairs CSV not found: {pairs_input}")
        pairs = read_pairs_csv(pairs_input, expected_video_name=video_path.name)
        stats = {
            "video_count": None,
            "lidar_count": None,
            "min_abs_delta": None,
            "max_abs_delta": None,
        }
    else:
        vts_path, _ = resolve_video_timestamps_path(
            video_dir, video_path, explicit_path=args.video_timestamps
        )
        if not lts_path.exists():
            raise FileNotFoundError(f"Missing lidar timestamps: {lts_path}")
        video_ts_ns = read_timestamps_ns(vts_path)
        lidar_ts_ns = read_timestamps_ns(lts_path)
        video_ts_s = [(i, ns / NS_PER_SEC) for i, ns in video_ts_ns]
        lidar_ts_s = [(i, ns / NS_PER_SEC) for i, ns in lidar_ts_ns]
        stats = describe_gaps(video_ts_s, lidar_ts_s)
        tol_ns = _decimal_seconds_to_ns(str(args.tolerance))
        pairs_ns = align_pairs_ns(video_ts_ns, lidar_ts_ns, tol_ns, mode=args.match_mode)
        pairs = [(v, l, d / NS_PER_SEC) for v, l, d in pairs_ns]

    if not pairs:
        if args.pairs is not None:
            print("No pairs found in provided CSV. Nothing to do.")
        else:
            print("No pairs found within tolerance. Nothing to do.")
            print(
                f"Video frames: {stats['video_count']}, Lidar frames: {stats['lidar_count']}, "
                f"nearest abs delta: min={stats['min_abs_delta']}, max={stats['max_abs_delta']}"
            )
        return

    if args.pairs is not None:
        print(f"Loaded {len(pairs)} pairs from {args.pairs}")
    else:
        print(f"Matched {len(pairs)} pairs (tolerance {args.tolerance:.3f}s)")

    synced_dir = session_dir / "synced"
    video_frames_dir = synced_dir / f"video_frames_{video_path.stem}"
    lidar_frames_dir = synced_dir / "lidar_frames"
    pairs_csv = synced_dir / f"pairs_{video_path.stem}.csv"

    if write_assets:
        ensure_dir(video_frames_dir)
        ensure_dir(lidar_frames_dir)

    pair_map: Dict[int, List[Tuple[int, float]]] = {}
    for v, l, d in pairs:
        pair_map.setdefault(v, []).append((l, d))

    out_path = video_dir / f"{video_path.stem}_synced.mp4"
    cap = cv2.VideoCapture(str(video_path))
    writer: Optional[cv2.VideoWriter] = None
    csv_handle = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open source video: {video_path}")

        fps_meta = cap.get(cv2.CAP_PROP_FPS)
        fps_out = (
            args.video_fps_out
            if args.video_fps_out and args.video_fps_out > 0
            else (fps_meta if fps_meta and fps_meta > 0 else 10.0)
        )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"Invalid source video dimensions ({width}x{height}): {video_path}"
            )

        writer = open_video_writer(out_path, fps_out, width, height)

        if write_assets:
            csv_handle = pairs_csv.open("w", newline="")
            w = csv.writer(csv_handle)
            w.writerow(
                ["video_name", "video_idx", "lidar_idx", "delta_s", "video_png", "lidar_bin"]
            )
        else:
            w = None

        selected_frames = sorted(pair_map.keys())
        max_frame_idx = selected_frames[-1] if selected_frames else -1

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx > max_frame_idx:
                break
            if frame_idx not in pair_map:
                frame_idx += 1
                continue

            entries = pair_map[frame_idx]

            video_name = f"video_{frame_idx:06d}.png"
            video_out = video_frames_dir / video_name
            if write_assets:
                cv2.imwrite(str(video_out), frame)

            first_lidar_idx, first_delta = entries[0]
            text = f"lidar {first_lidar_idx} | dt {first_delta * 1000:.1f} ms"
            cv2.putText(
                frame,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if write_assets and w is not None:
                for lidar_idx, delta in entries:
                    lidar_name = f"frame_{lidar_idx:06d}.bin"
                    lidar_src = lidar_dir / lidar_name
                    lidar_dst = lidar_frames_dir / lidar_name
                    if lidar_src.exists():
                        shutil.copy2(lidar_src, lidar_dst)
                    else:
                        print(f"Warning: lidar frame missing: {lidar_src}")

                    w.writerow([
                        video_path.name,
                        frame_idx,
                        lidar_idx,
                        f"{delta:.9f}",
                        str(video_out.relative_to(session_dir)),
                        str(lidar_dst.relative_to(session_dir)),
                    ])

            writer.write(frame)
            frame_idx += 1
    finally:
        if csv_handle is not None:
            csv_handle.close()
        cap.release()
        if writer is not None:
            writer.release()

    print(f"Wrote annotated video to {out_path}")
    if write_assets:
        print(f"Pairs CSV: {pairs_csv}")
        print(f"Video frames dir: {video_frames_dir}")
        print(f"Lidar frames dir: {lidar_frames_dir}")


if __name__ == "__main__":
    main()
