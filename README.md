# LiDAR–Video Sync Toolkit

A ROS 2 toolkit for synchronized LiDAR–video data acquisition, processing, visualization, and export.

The toolkit combines camera and LiDAR recording, timestamp-based frame alignment, point-cloud playback, and ROS 2 bag export. Originally developed and deployed on a Unitree B2 quadruped, its acquisition layer uses Unitree SDK2 (`FrontVideoClient`) for front-camera capture and ROS 2 `PointCloud2` for LiDAR input, while the offline utilities operate on a standardized session format.

## Components

| Component | Entry Point | Source | Role |
| --- | --- | --- | --- |
| Recorder | `recorder_node_sdk2` | [recorder_node_sdk2.py](lidar_video_sync_toolkit/lidar_video_sync_toolkit/recorder_node_sdk2.py) | Records Unitree B2 front video and ROS 2 `PointCloud2` scans with CSV timestamps. |
| Synchronizer | `sync_and_export` | [sync_and_export.py](lidar_video_sync_toolkit/lidar_video_sync_toolkit/sync_and_export.py) | Matches video and LiDAR frames by nearest timestamp and renders an annotated MP4. |
| RViz Player | `play_lidar_rviz` | [play_lidar_rviz.py](lidar_video_sync_toolkit/lidar_video_sync_toolkit/play_lidar_rviz.py) | Publishes `.bin` point clouds as `PointCloud2` at a fixed rate. |
| Visualizer | `visualizer` | [visualizer.py](lidar_video_sync_toolkit/lidar_video_sync_toolkit/visualizer.py) | Interactive Open3D viewer for `.bin` sequences. |
| rosbag2 Exporter | `bag_lidar_from_bins` | [bag_lidar_from_bins.py](lidar_video_sync_toolkit/lidar_video_sync_toolkit/bag_lidar_from_bins.py) | Writes `.bin` scans and timestamps into a rosbag2 MCAP directory. |

Launch file for recording: [recorder_sdk2.launch.py](lidar_video_sync_toolkit/launch/recorder_sdk2.launch.py).

## Architecture

```mermaid
flowchart LR
    Cam[Unitree SDK2 Camera Adapter] --> Rec[Recorder]
    Lid[ROS 2 PointCloud2] --> Rec

    Rec --> Vid[Front Video + Timestamps]
    Rec --> PC[LiDAR Binaries + Timestamps]

    Vid --> Sync[Synchronizer]
    PC --> Sync

    Sync --> Matched[Pairs CSV + Matched Frames + Annotated Video]

    PC --> RViz[RViz Player]
    PC --> Vis[Open3D Visualizer]
    PC --> Bag[rosbag2 Exporter]
```

## Installation

Clone the repository into a ROS 2 workspace, install the rosbag2 MCAP and Python dependencies, and build:

```bash
# Replace humble with your installed ROS 2 distribution
export ROS_DISTRO=humble
source /opt/ros/${ROS_DISTRO}/setup.bash

sudo apt install \
    ros-${ROS_DISTRO}-rosbag2-py \
    ros-${ROS_DISTRO}-rosbag2-storage-mcap

mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/jinfengw03/lidar_video_sync_toolkit.git

python3 -m pip install \
    -r lidar_video_sync_toolkit/lidar_video_sync_toolkit/requirements.txt

cd ~/ros2_ws
colcon build --packages-select lidar_video_sync_toolkit
source install/setup.bash
```

Optional Python packages, installed only for the workflows that use them:

```bash
pip install open3d          # Open3D visualizer
pip install unitree_sdk2py  # Unitree B2 recorder
```

## Usage

### Recording

Starts the recorder node and saves a timestamped session folder under `output_base_dir`. Stop with `Ctrl+C`.

```bash
ros2 launch lidar_video_sync_toolkit recorder_sdk2.launch.py \
    output_base_dir:=~/Videos \
    lidar_topic:=/rslidar_points \
    video_fps:=21
```

Available launch arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `output_base_dir` | `~/Videos` | Parent directory for `YYYYMMDD_HHMMSS/` session folders. |
| `lidar_topic` | `/rslidar_points` | Subscribed `sensor_msgs/msg/PointCloud2` topic. |
| `video_fps` | `21` | Target frame rate for the recorded MP4. |
| `network_interface` | `""` | Network interface passed to Unitree SDK2. |

### Synchronization

Matches video and LiDAR frames within `--tolerance` seconds (`video2lidar` or `lidar2video`), writes the pairs CSV, matched video frames, and copied LiDAR scans under `session/synced/`, and writes the annotated video to `session/video/<video_stem>_synced.mp4`.

```bash
ros2 run lidar_video_sync_toolkit sync_and_export \
    --session /path/to/session \
    --video front.mp4 \
    --tolerance 0.05 \
    --match-mode video2lidar
```

Video timestamps are resolved in order: `--video-timestamps`, `video/<video_stem>_timestamps.csv`, then `video/video_timestamps.csv`.

Reuse an existing pairs CSV to render only the annotated video:

```bash
ros2 run lidar_video_sync_toolkit sync_and_export \
    --session /path/to/session \
    --video front.mp4 \
    --pairs /path/to/pairs_front.csv \
    --video-fps-out 15
```

Match timestamps and render only the annotated video without writing pairs or copied frames:

```bash
ros2 run lidar_video_sync_toolkit sync_and_export \
    --session /path/to/session \
    --video front.mp4 \
    --export-video-only
```

### RViz Playback

Fixed-rate playback of float32 `[x, y, z, intensity]` `.bin` scans as `sensor_msgs/msg/PointCloud2`.

```bash
ros2 run lidar_video_sync_toolkit play_lidar_rviz \
    /path/to/session/lidar \
    --topic /lidar/points \
    --frame-id lidar \
    --fps 10
```

Pass `--pairs /path/to/pairs_front.csv` instead of a directory to play matched frames, or `--total-time <seconds>` to derive the playback rate from a target duration.

### Open3D Visualization

Opens an interactive viewer over `session/lidar/*.bin`.

```bash
ros2 run lidar_video_sync_toolkit visualizer /path/to/session
```

Controls: `Space` play/pause, `N`/`B` next/previous frame, `C` cycle `intensity`/`height`/`distance`, `+`/`-` point size, `Q`/`Esc` quit.

### rosbag2 Export

Converts `.bin` frames and a timestamp CSV into a rosbag2 directory using MCAP storage. Parsed timestamps are written to both the `PointCloud2` header and the bag record timestamp.

Supported timestamp CSV formats:

1. Three-column integer timestamps: `frame_idx,sec,nanosec`
2. Two-column decimal timestamps: `frame_idx,timestamp`
3. Single-column decimal timestamps: `timestamp`

```bash
ros2 run lidar_video_sync_toolkit bag_lidar_from_bins \
    /path/to/session/lidar \
    --timestamps /path/to/session/lidar/lidar_timestamps.csv \
    --output /path/to/lidar_bag \
    --topic /lidar/points \
    --frame-id lidar
```

Output directory:

```text
lidar_bag/
├── metadata.yaml
└── lidar_bag_0.mcap
```

Inspect or replay with standard ROS 2 tools:

```bash
ros2 bag info /path/to/lidar_bag --storage mcap
ros2 bag play /path/to/lidar_bag --storage mcap
```

Pass `--strict-monotonic` to fail on duplicate or decreasing timestamps instead of warning.

## Session Layout

```text
session/
├── lidar/
│   ├── frame_000000.bin
│   └── lidar_timestamps.csv
├── video/
│   ├── front.mp4
│   ├── video_timestamps.csv
│   └── front_synced.mp4
└── synced/
    ├── pairs_front.csv
    ├── video_frames_front/
    └── lidar_frames/
```

## Timing

- Both streams use the node's ROS clock. Video timestamps are sampled immediately after `GetImageSample()` returns, while LiDAR timestamps are sampled when the `PointCloud2` callback arrives.
- `play_lidar_rviz` uses fixed-rate playback. Use `ros2 bag play` on an exported rosbag2 MCAP bag to replay saved message timestamps.

## Testing

```bash
pytest -v lidar_video_sync_toolkit/test
```

## License

Original code is licensed under the [MIT License](LICENSE). Standard ROS 2 linter test files retain their upstream Apache-2.0 notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
