# lidar-video-sync-toolkit

Utilities to align and play back LiDAR point clouds with video frames, export synced media, and convert LiDAR binaries to rosbag (MCAP).

## Components

- Sync & export: [sync_and_export.py](src/lidar_video_sync_toolkit/sync_and_export.py)
- RViz playback of `.bin` clouds: [play_lidar_rviz.py](src/lidar_video_sync_toolkit/lidar_video_sync_toolkit/play_lidar_rviz.py)
- Bag writer (MCAP): [bag_lidar_from_bins.py](src/lidar_video_sync_toolkit/lidar_video_sync_toolkit/bag_lidar_from_bins.py)

## Requirements

- ROS 2 (tested on Foxy/Humble) with `rclpy` and `sensor_msgs`
- Python packages: `numpy`, `opencv-python`, `open3d` (optional), `mcap`, `unitree_sdk2py` (for Unitree capture) — see [requirements.txt](src/lidar_video_sync_toolkit/requirements.txt)

Install Python deps:

```bash
pip install -r src/lidar_video_sync_toolkit/requirements.txt
```

## Workflows

### 1) Build pairs between video frames and LiDAR frames

Generate a pairs CSV and synced assets (default video→lidar matching; swap with `--match-mode lidar2video`). Video timestamp CSV must be named `<video_stem>_timestamps.csv` in the same `video/` folder.

```bash
python src/lidar_video_sync_toolkit/sync_and_export.py \
    --session /path/to/session \
    --video front.mp4 \
    --tolerance 0.05 \
    --match-mode video2lidar
```

Outputs under `session/synced/`:
- `pairs_<video_stem>.csv` with columns `video_name,video_idx,lidar_idx,delta_s,video_png,lidar_bin`
- `video_frames_<video_stem>/` and `lidar_frames/`
- `<video_stem>_synced.mp4` (annotated, fixed-rate at source FPS or override below)

Options:
- `--video-fps-out <fps>` override output FPS (default: source FPS, fallback 10)
- `--export-video-only` skip frame copying/CSV rewrite and just render video
- `--pairs <csv>` reuse an existing pairs file (skips matching) and render only listed frames

### 2) Export only a video from an existing pairs file

```bash
python src/lidar_video_sync_toolkit/sync_and_export.py \
    --session /path/to/session \
    --video Third_POV.MP4 \
    --pairs /path/to/pairs_Third_POV.csv \
    --export-video-only \
    --video-fps-out 15
```

Only frames listed in the pairs CSV are rendered; no new CSV or frame copies are produced.

### 3) Play LiDAR `.bin` files into RViz

Fixed-rate playback (default 10 Hz) of KITTI-style `.bin` files as `sensor_msgs/PointCloud2`.

```bash
ros2 run lidar_video_sync_toolkit play_lidar_rviz \
    /path/to/lidar_dir \
    --topic /lidar/points \
    --frame-id lidar \
    --fps 10
```

Extras:
- `--pairs <pairs.csv>`: play only bins listed in the pairs file (uses `lidar_bin` column paths)
- `--start-sec <utc_seconds>`: filter lidar_timestamps.csv by absolute seconds before playback
- `--total-time <seconds>`: derive FPS from a target total duration
- 2-second pause before publishing to give you time to start screen recording

### 4) Convert LiDAR `.bin` + timestamps to rosbag (MCAP)

```bash
python src/lidar_video_sync_toolkit/lidar_video_sync_toolkit/bag_lidar_from_bins.py \
    /path/to/lidar_dir \
    --timestamps /path/to/lidar_timestamps.csv \
    --output /path/to/lidar_bag \
    --topic /lidar/points \
    --frame-id lidar
```

Notes:
- Timestamps CSV format: `frame_id,sec,nanosec` (nanosec scaled by 1e-9). Single- or two-column fallbacks are supported.
- Only `.bin` files whose trailing digits match `frame_id` are written; others are skipped.
- MCAP storage is used; play with `ros2 bag play <bag_dir> --storage mcap`.

## Typical session layout

```
session_root/
    lidar/
        frame_000001.bin
        lidar_timestamps.csv
    video/
        Third_POV.MP4
        Third_POV_timestamps.csv
    synced/
        pairs_Third_POV.csv
        video_frames_Third_POV/
        lidar_frames/
```

## Tips

- If pairs CSV is provided, the tool ignores timestamp CSVs and uses only the listed frames.
- For long sessions, use `--export-video-only` with `--pairs` to re-render quickly without disk churn.
- Ensure `lidar_bag` playback uses the MCAP storage plugin.
