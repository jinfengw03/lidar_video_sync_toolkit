#!/usr/bin/env python3
"""
Post-process a recording session to align lidar frames with video frames.
Outputs:
- synced/pairs.csv : video_idx,lidar_idx,delta_s,video_png,lidar_bin
- synced/video_frames/*.png : extracted matched video frames
- synced/lidar_frames/*.bin : copied lidar frames for matched pairs
- video/front_synced.mp4 : annotated video showing matched lidar index/delta

Usage example:
    python sync_and_export.py --session /home/jiachenli/Videos/20251212_153000 \
        --tolerance 0.05
"""
from __future__ import annotations

import argparse
import bisect
import csv
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def read_timestamps(csv_path: Path) -> List[Tuple[int, float]]:
    ts: List[Tuple[int, float]] = []
    with csv_path.open() as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 3:
                continue
            idx = int(row[0])
            sec = float(row[1])
            nsec = float(row[2])
            ts.append((idx, sec + nsec * 1e-9))
    return ts


def read_pairs_csv(pairs_path: Path, expected_video_name: str | None = None) -> List[Tuple[int, int, float]]:
    pairs: List[Tuple[int, int, float]] = []
    with pairs_path.open() as f:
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
                delta = float(row[col_delta]) if col_delta is not None and col_delta < len(row) else 0.0
                pairs.append((vid_idx, lid_idx, delta))
            except (ValueError, IndexError):
                continue
    return pairs


def align_pairs(
    video_ts: List[Tuple[int, float]],
    lidar_ts: List[Tuple[int, float]],
    tolerance: float,
    mode: str = "video2lidar",
) -> List[Tuple[int, int, float]]:
    """Return pairs (video_idx, lidar_idx, delta_s) within tolerance.

    mode:
      - "video2lidar": each video frame picks nearest lidar (lidar may be reused).
      - "lidar2video": each lidar frame picks nearest video (video may be reused).
    Delta is signed (lidar_time - video_time). Frames with no match within tolerance are skipped.
    """
    if not video_ts or not lidar_ts:
        return []

    v_sorted = sorted(video_ts, key=lambda x: x[1])
    l_sorted = sorted(lidar_ts, key=lambda x: x[1])
    lidar_times = [t for _, t in l_sorted]

    pairs: List[Tuple[int, int, float]] = []

    if mode == "video2lidar":
        for vid_idx, vtime in v_sorted:
            pos = bisect.bisect_left(lidar_times, vtime)
            candidates = [pos - 1, pos, pos + 1]
            candidates = [c for c in candidates if 0 <= c < len(l_sorted)]
            if not candidates:
                continue
            best = min(candidates, key=lambda k: abs(l_sorted[k][1] - vtime))
            delta = l_sorted[best][1] - vtime
            if abs(delta) <= tolerance:
                lid_idx, _ = l_sorted[best]
                pairs.append((vid_idx, lid_idx, delta))

    elif mode == "lidar2video":
        # Swap roles: for each lidar, pick nearest video; delta still lidar - video.
        video_times = [t for _, t in v_sorted]
        for lid_idx, ltime in l_sorted:
            pos = bisect.bisect_left(video_times, ltime)
            candidates = [pos - 1, pos, pos + 1]
            candidates = [c for c in candidates if 0 <= c < len(v_sorted)]
            if not candidates:
                continue
            best = min(candidates, key=lambda k: abs(v_sorted[k][1] - ltime))
            delta = ltime - v_sorted[best][1]
            if abs(delta) <= tolerance:
                vid_idx, _ = v_sorted[best]
                pairs.append((vid_idx, lid_idx, delta))

    else:
        raise ValueError(f"Unknown match mode: {mode}")

    return pairs


def describe_gaps(video_ts: List[Tuple[int, float]], lidar_ts: List[Tuple[int, float]]):
    if not video_ts or not lidar_ts:
        return {
            "video_count": len(video_ts),
            "lidar_count": len(lidar_ts),
            "min_abs_delta": None,
            "max_abs_delta": None,
        }

    lidar_times = [t for _, t in lidar_ts]
    lidar_times_sorted = sorted(lidar_times)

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync lidar and video frames")
    parser.add_argument("--session", required=True, help="Session directory containing video/ and lidar/")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Max allowed time diff in seconds (default 0.05s)")
    parser.add_argument("--video", default="front.mp4", help="Video filename inside session/video/")
    parser.add_argument(
        "--match-mode",
        choices=["video2lidar", "lidar2video"],
        default="video2lidar",
        help="video2lidar: each video frame picks nearest lidar (reuse allowed); lidar2video: each lidar picks nearest video (reuse allowed)",
    )
    parser.add_argument("--export-video-only", action="store_true", help="Only write the synced video; skip copying frames and writing pairs CSV")
    parser.add_argument("--video-fps-out", type=float, default=None, help="Override output video FPS (default: source FPS or 10.0 fallback)")
    parser.add_argument("--pairs", type=Path, default=None, help="Path to existing pairs CSV; if set, skip matching and use listed pairs")
    args = parser.parse_args()

    session_dir = Path(args.session).expanduser().resolve()
    video_dir = session_dir / "video"
    lidar_dir = session_dir / "lidar"
    video_path = video_dir / args.video
    vts_path = video_dir / f"{video_path.stem}_timestamps.csv"
    lts_path = lidar_dir / "lidar_timestamps.csv"

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not args.pairs:
        if not vts_path.exists():
            raise FileNotFoundError(f"Missing video timestamps: {vts_path}")
        if not lts_path.exists():
            raise FileNotFoundError(f"Missing lidar timestamps: {lts_path}")

    if args.pairs:
        if not args.pairs.exists():
            raise FileNotFoundError(f"Pairs CSV not found: {args.pairs}")
        pairs = read_pairs_csv(args.pairs, expected_video_name=video_path.name)
        video_ts = []
        lidar_ts = []
        stats = {
            "video_count": None,
            "lidar_count": None,
            "min_abs_delta": None,
            "max_abs_delta": None,
        }
    else:
        video_ts = read_timestamps(vts_path)
        lidar_ts = read_timestamps(lts_path)
        stats = describe_gaps(video_ts, lidar_ts)
        pairs = align_pairs(video_ts, lidar_ts, args.tolerance, mode=args.match_mode)

    synced_dir = ensure_dir(session_dir / "synced")
    video_frames_dir = ensure_dir(synced_dir / f"video_frames_{video_path.stem}")
    lidar_frames_dir = ensure_dir(synced_dir / "lidar_frames")
    pairs_csv = synced_dir / f"pairs_{video_path.stem}.csv"

    if not pairs:
        if args.pairs:
            print("No pairs found in provided CSV. Nothing to do.")
        else:
            print("No pairs found within tolerance. Nothing to do.")
            print(
                f"Video frames: {stats['video_count']}, Lidar frames: {stats['lidar_count']}, "
                f"nearest abs delta: min={stats['min_abs_delta']}, max={stats['max_abs_delta']}"
            )
        return

    if args.pairs:
        print(f"Loaded {len(pairs)} pairs from {args.pairs}")
    else:
        print(f"Matched {len(pairs)} pairs (tolerance {args.tolerance:.3f}s)")

    # Build a lookup from video_idx to list of (lidar_idx, delta) (allow reuse/multiple matches)
    pair_map: Dict[int, List[Tuple[int, float]]] = {}
    for v, l, d in pairs:
        pair_map.setdefault(v, []).append((l, d))

    cap = cv2.VideoCapture(str(video_path))
    fps_meta = cap.get(cv2.CAP_PROP_FPS)
    fps_out = args.video_fps_out if args.video_fps_out and args.video_fps_out > 0 else (fps_meta if fps_meta and fps_meta > 0 else 10.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = video_dir / f"{video_path.stem}_synced.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps_out, (width, height))
    if not writer.isOpened():
        print("Warning: avc1 not available, falling back to mp4v")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_out, (width, height))

    # Save pairs CSV and frames unless export-video-only is set or pairs CSV provided
    csv_handle = None if (args.export_video_only or args.pairs) else pairs_csv.open("w", newline="")
    w = None if csv_handle is None else csv.writer(csv_handle)
    if w:
        w.writerow(["video_name", "video_idx", "lidar_idx", "delta_s", "video_png", "lidar_bin"])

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

        # Save video frame once per video_idx unless export-only
        video_name = f"video_{frame_idx:06d}.png"
        video_out = video_frames_dir / video_name
        if not args.export_video_only:
            cv2.imwrite(str(video_out), frame)

        # Annotate using the first match for on-screen text
        first_lidar_idx, first_delta = entries[0]
        text = f"lidar {first_lidar_idx} | dt {first_delta*1000:.1f} ms"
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

        # Write CSV rows and copy lidar frames for all matches unless export-only or pairs provided
        if not args.export_video_only and not args.pairs:
            for lidar_idx, delta in entries:
                lidar_name = f"frame_{lidar_idx:06d}.bin"
                lidar_src = lidar_dir / lidar_name
                lidar_dst = lidar_frames_dir / lidar_name
                if lidar_src.exists():
                    shutil.copy(lidar_src, lidar_dst)
                else:
                    print(f"Warning: lidar frame missing: {lidar_src}")

                w.writerow([
                    video_path.name,
                    frame_idx,
                    lidar_idx,
                    f"{delta:.6f}",
                    str(video_out.relative_to(session_dir)),
                    str((lidar_frames_dir / lidar_name).relative_to(session_dir)),
                ])

        writer.write(frame)
        frame_idx += 1

    if csv_handle:
        csv_handle.close()

    cap.release()
    writer.release()
    print(f"Wrote annotated video to {out_path}")
    print(f"Pairs CSV: {pairs_csv}")
    print(f"Video frames dir: {video_frames_dir}")
    print(f"Lidar frames dir: {lidar_frames_dir}")


if __name__ == "__main__":
    main()
