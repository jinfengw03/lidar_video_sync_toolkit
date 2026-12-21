# lidar_video_sync_toolkit

A ROS 2 toolkit for recording, aligning, playing back, visualizing, and exporting
synchronized LiDAR point clouds and front-camera video streams collected on a
Unitree B2 quadruped robot.

## Table of Contents

- [Overview & Motivation](#overview--motivation)
- [Features & Components](#features--components)
- [Architecture & Workflow](#architecture--workflow)
- [Repository Structure](#repository-structure)
- [Dependencies & Installation](#dependencies--installation)
- [Workflows & Usage](#workflows--usage)
  - [1. Recording (Unitree B2 SDK2 + ROS 2)](#1-recording-unitree-b2-sdk2--ros-2)
  - [2. LiDAR–Video Synchronization](#2-lidarvideo-synchronization)
  - [3. RViz Playback (Fixed-Rate)](#3-rviz-playback-fixed-rate)
  - [4. Open3D Interactive Visualization](#4-open3d-interactive-visualization)
  - [5. rosbag2 / MCAP Export](#5-rosbag2--mcap-export)
- [CLI Reference Summary](#cli-reference-summary)
- [Typical Session Layout](#typical-session-layout)
- [Timestamp Semantics & Known Limitations](#timestamp-semantics--known-limitations)
- [Testing](#testing)
- [License & Acknowledgments](#license--acknowledgments)

---

## Overview & Motivation

During real-world quadruped experiments (such as Unitree B2 human-following and
navigation deployments), front-camera video delivered over Unitree SDK2 and
LiDAR point clouds arriving over ROS 2 `PointCloud2` topics are captured
asynchronously at different rates. This toolkit provides a lightweight,
reproducible workflow to:

1. Record both streams with host-side ROS clock timestamps.
2. Pair frames offline using exact integer-nanosecond nearest-neighbor matching.
3. Inspect point clouds interactively in Open3D or publish them to RViz.
4. Export frame-matched LiDAR scans to standard ROS 2 `rosbag2` directories
   backed by the MCAP storage plugin.

## Features & Components

| Component | Entry Point (`ros2 run lidar_video_sync_toolkit <name>`) | Purpose |
| --- | --- | --- |
| **Recorder** | `recorder_node_sdk2` | Subscribes to a ROS 2 `PointCloud2` topic, captures Unitree B2 front-camera frames via `unitree_sdk2py`, writes KITTI-style float32 `.bin` scans, `video/front.mp4`, and CSV timestamps. |
| **Synchronizer** | `sync_and_export` | Aligns video and LiDAR frames within a configurable tolerance using integer-nanosecond timestamps (`video2lidar` or `lidar2video`), optionally exports matched PNG/BIN assets and pairs CSV, and renders an annotated MP4. |
| **RViz Player** | `play_lidar_rviz` | Publishes `.bin` point clouds as `sensor_msgs/msg/PointCloud2` at a **fixed rate** (`--fps` or `--total-time`), either from a LiDAR directory or a pairs CSV. |
| **Visualizer** | `visualizer` | Interactive Open3D point-cloud viewer with intensity, height, and distance coloring and keyboard playback controls. |
| **rosbag2 Exporter** | `bag_lidar_from_bins` | Converts `.bin` scans and timestamp CSVs into a standard ROS 2 `rosbag2` directory (`metadata.yaml` + `*_0.mcap`) using `rosbag2_py.SequentialWriter` and MCAP storage. |

A ROS 2 launch file is also included: `lidar_video_sync_toolkit/launch/recorder_sdk2.launch.py`.

## Architecture & Workflow

```mermaid
flowchart LR
    L["ROS 2 LiDAR Topic\n(sensor_msgs/PointCloud2)"] --> R["recorder_node_sdk2"]
    C["Unitree B2 Front Camera\n(unitree_sdk2py)"] --> R
    R --> LD["session/lidar/\nframe_*.bin + lidar_timestamps.csv"]
    R --> VD["session/video/\nfront.mp4 + video_timestamps.csv"]
    LD --> S["sync_and_export"]
    VD --> S
    S --> SY["session/synced/\npairs_*.csv, video_frames_*/, lidar_frames/"]
    S --> SV["session/video/\n<video_stem>_synced.mp4"]
    LD --> P["play_lidar_rviz\n(fixed-rate PointCloud2)"]
    SY --> P
    LD --> V["visualizer\n(Open3D viewer)"]
    LD --> B["bag_lidar_from_bins\n(rosbag2_py + MCAP)"]
    B --> BG["lidar_bag/\nmetadata.yaml + lidar_bag_0.mcap"]
```

## Repository Structure

```text
lidar_video_sync_toolkit/
├── README.md
├── LICENSE                                         # MIT License (original code)
├── THIRD_PARTY_NOTICES.md                          # Retained OSRF Apache-2.0 headers
├── .gitignore
└── lidar_video_sync_toolkit/                       # ROS 2 ament_python package
    ├── package.xml
    ├── setup.py
    ├── setup.cfg
    ├── requirements.txt
    ├── sync_and_export.py                          # Compatibility wrapper -> package module
    ├── launch/
    │   └── recorder_sdk2.launch.py
    ├── resource/
    │   └── lidar_video_sync_toolkit
    ├── lidar_video_sync_toolkit/
    │   ├── __init__.py
    │   ├── recorder_node_sdk2.py
    │   ├── sync_and_export.py
    │   ├── play_lidar_rviz.py
    │   ├── visualizer.py
    │   └── bag_lidar_from_bins.py
    └── test/
        ├── test_copyright.py                       # OSRF Apache-2.0 linter test
        ├── test_flake8.py                          # OSRF Apache-2.0 linter test
        ├── test_pep257.py                          # OSRF Apache-2.0 linter test
        ├── test_sync_and_export.py
        ├── test_play_lidar_rviz.py
        ├── test_recorder_node_sdk2.py
        ├── test_visualizer.py
        ├── test_bag_lidar_from_bins.py
        └── test_ros2_integration.py                # Runs when ROS 2 + rosbag2_py are installed
```

## Dependencies & Installation

### System & ROS 2 Dependencies

- ROS 2 (`rclpy`, `sensor_msgs`, `std_msgs`, `builtin_interfaces`, `launch`, `launch_ros`)
- `rosbag2_py` and `rosbag2_storage_mcap` (required for `bag_lidar_from_bins`)
  - Example on Ubuntu/ROS 2: `sudo apt install ros-${ROS_DISTRO}-rosbag2-py ros-${ROS_DISTRO}-rosbag2-storage-mcap`

### Python Dependencies

Install core Python packages (and optional workflow dependencies as needed):

```bash
pip install -r lidar_video_sync_toolkit/requirements.txt
# Optional:
pip install open3d              # For interactive Open3D visualizer
pip install unitree_sdk2py      # For Unitree B2 front-camera recording
```

### Build in a ROS 2 Workspace

Copy or symlink the inner package folder (`lidar_video_sync_toolkit/`) into your
workspace's `src/` directory, then build with `colcon`:

```bash
mkdir -p ~/ros2_ws/src
ln -s /path/to/repo/lidar_video_sync_toolkit ~/ros2_ws/src/lidar_video_sync_toolkit
cd ~/ros2_ws
colcon build --packages-select lidar_video_sync_toolkit
source install/setup.bash
```

*(You can also run `sync_and_export` and unit tests directly from the source
checkout without a ROS 2 installation.)*

---

## Workflows & Usage

### 1. Recording (Unitree B2 SDK2 + ROS 2)

Requires `unitree_sdk2py` and an active ROS 2 `PointCloud2` topic. Stop
recording with `Ctrl+C`.

```bash
ros2 launch lidar_video_sync_toolkit recorder_sdk2.launch.py \
    output_base_dir:=~/Videos \
    lidar_topic:=/rslidar_points \
    video_fps:=21 \
    network_interface:=
```

Launch arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `output_base_dir` | `~/Videos` | Base directory; creates a timestamped session folder `YYYYMMDD_HHMMSS/`. |
| `lidar_topic` | `/rslidar_points` | Input `sensor_msgs/msg/PointCloud2` topic. |
| `video_fps` | `21` | Target FPS written into the MP4 header and used for rate warnings. |
| `network_interface` | `""` | Network interface name for Unitree SDK2 (`""` = default). |

Recording writes `lidar/frame_XXXXXX.bin`, `lidar/lidar_timestamps.csv`,
`video/front.mp4` (prefers `avc1` with `mp4v` fallback), and
`video/video_timestamps.csv`.

### 2. LiDAR–Video Synchronization

**Normal synchronization mode** (writes pairs CSV, extracted PNGs, copied `.bin`
files under `session/synced/`, and the annotated video under `session/video/`):

```bash
ros2 run lidar_video_sync_toolkit sync_and_export \
    --session /path/to/session \
    --video front.mp4 \
    --tolerance 0.05 \
    --match-mode video2lidar
```

Direct source execution via compatibility wrapper is also supported:

```bash
python3 lidar_video_sync_toolkit/sync_and_export.py \
    --session /path/to/session \
    --video front.mp4 \
    --tolerance 0.05
```

Timestamp lookup order:
1. Explicit `--video-timestamps <csv>` (must exist).
2. `session/video/<video_stem>_timestamps.csv`.
3. Fallback to recorder default `session/video/video_timestamps.csv` (prints a warning).

**Reuse an existing pairs CSV** (exports **only** `session/video/<video_stem>_synced.mp4`; does not create `synced/` directories, rewrite CSVs, or copy frames):

```bash
ros2 run lidar_video_sync_toolkit sync_and_export \
    --session /path/to/session \
    --video front.mp4 \
    --pairs /path/to/pairs_front.csv \
    --video-fps-out 15
```

**Export annotated video only from timestamps** (matches timestamps normally, writes **only** `session/video/<video_stem>_synced.mp4`):

```bash
ros2 run lidar_video_sync_toolkit sync_and_export \
    --session /path/to/session \
    --video front.mp4 \
    --export-video-only \
    --video-fps-out 15
```

### 3. RViz Playback (Fixed-Rate)

Publishes KITTI-style float32 `[x, y, z, intensity]` `.bin` scans as
`sensor_msgs/msg/PointCloud2` using a **fixed-rate timer** (`--fps` or
`--total-time`). It does **not** reproduce original inter-frame sensor timing.

Directory mode:

```bash
ros2 run lidar_video_sync_toolkit play_lidar_rviz \
    /path/to/session/lidar \
    --topic /lidar/points \
    --frame-id lidar \
    --fps 10
```

Pairs mode (does not require passing `lidar_dir`):

```bash
ros2 run lidar_video_sync_toolkit play_lidar_rviz \
    --pairs /path/to/session/synced/pairs_front.csv \
    --topic /lidar/points \
    --frame-id lidar \
    --total-time 30
```

### 4. Open3D Interactive Visualization

Requires `open3d`:

```bash
ros2 run lidar_video_sync_toolkit visualizer /path/to/session
```

Controls: `Space` (play/pause), `N` / `B` (next/previous frame), `C` (cycle
`intensity` / `height` / `distance`), `+` / `-` (point size), `Q` / `Esc` (quit).

### 5. rosbag2 / MCAP Export

Converts `.bin` frames and timestamp CSVs into a **standard ROS 2 `rosbag2`
directory** using `rosbag2_py.SequentialWriter` with `storage_id="mcap"`. Refuses
to overwrite an existing output directory.

```bash
ros2 run lidar_video_sync_toolkit bag_lidar_from_bins \
    /path/to/session/lidar \
    --timestamps /path/to/session/lidar/lidar_timestamps.csv \
    --output /path/to/lidar_bag \
    --topic /lidar/points \
    --frame-id lidar
```

Expected output layout:

```text
lidar_bag/
├── metadata.yaml
└── lidar_bag_0.mcap
```

Inspect and play back with standard ROS 2 tools:

```bash
ros2 bag info /path/to/lidar_bag --storage mcap
ros2 bag play /path/to/lidar_bag --storage mcap
```

- Supported CSV formats: `frame_id,sec,nanosec` (exact integer nanoseconds),
  `frame_id,sec_decimal`, and single-column `sec_decimal`.
- Original timestamps are preserved verbatim in both `PointCloud2.header.stamp`
  and the bag record timestamp. Duplicate or decreasing timestamps trigger a
  warning (or fail if `--strict-monotonic` is passed).

---

## CLI Reference Summary

- `sync_and_export`: `--session`, `--video` (`front.mp4`), `--video-timestamps`, `--tolerance` (`0.05`), `--match-mode` (`video2lidar` | `lidar2video`), `--export-video-only`, `--video-fps-out`, `--pairs`.
- `play_lidar_rviz`: `[lidar_dir]`, `--timestamps`, `--pairs`, `--topic` (`/lidar/points`), `--frame-id` (`lidar`), `--fps` (`10.0`), `--total-time`, `--start-sec`, `--loop`.
- `visualizer`: `data_dir` (session directory containing `lidar/*.bin`).
- `bag_lidar_from_bins`: `lidar_dir`, `--timestamps`, `--output` (`<lidar_dir>/lidar_bag`), `--topic` (`/lidar/points`), `--frame-id` (`lidar`), `--strict-monotonic`.

## Typical Session Layout

```text
session_root/
├── lidar/
│   ├── frame_000000.bin
│   └── lidar_timestamps.csv          # frame_idx,sec,nanosec
├── video/
│   ├── front.mp4
│   ├── video_timestamps.csv          # recorder default (frame_idx,sec,nanosec)
│   └── front_synced.mp4              # written here by sync_and_export
└── synced/                           # created only in normal sync mode
    ├── pairs_front.csv               # video_name,video_idx,lidar_idx,delta_s,video_png,lidar_bin
    ├── video_frames_front/
    │   └── video_000000.png
    └── lidar_frames/
        └── frame_000000.bin
```

## Timestamp Semantics & Known Limitations

- **Host-side timestamps (not hardware sync)**: `recorder_node_sdk2` records
  the host ROS clock immediately after `GetImageSample()` returns (before JPEG
  decoding / MP4 writing) for video, and on `lidar_callback` arrival for LiDAR.
  These timestamps do not represent hardware camera exposure or LiDAR scan-start
  epochs, and remain subject to transport/scheduling latency.
- **Fixed-rate RViz playback**: `play_lidar_rviz` publishes on a fixed-rate
  timer and stamps outgoing headers with the current ROS clock. Use
  `ros2 bag play` on a `bag_lidar_from_bins` export to replay original timestamps.
- **Non-monotonic timestamps**: `bag_lidar_from_bins` warns about duplicate or
  decreasing timestamps rather than silently mutating source timestamps. Pass
  `--strict-monotonic` to reject non-increasing sequences.
- **Environment validation note**: Core Python logic is covered by unit tests
  that run without Unitree hardware or ROS 2. ROS 2 `rosbag2_py` / `mcap`
  integration tests live in `lidar_video_sync_toolkit/test/test_ros2_integration.py`
  and require an active ROS 2 installation with `rosbag2_py` and
  `rosbag2_storage_mcap` (they are cleanly skipped otherwise).

## Testing

Run the pure-Python unit tests (and ROS 2 integration tests when ROS 2 is sourced):

```bash
pytest -v \
    lidar_video_sync_toolkit/test/test_sync_and_export.py \
    lidar_video_sync_toolkit/test/test_play_lidar_rviz.py \
    lidar_video_sync_toolkit/test/test_recorder_node_sdk2.py \
    lidar_video_sync_toolkit/test/test_visualizer.py \
    lidar_video_sync_toolkit/test/test_bag_lidar_from_bins.py \
    lidar_video_sync_toolkit/test/test_ros2_integration.py
```

## License & Acknowledgments

Original code in this repository is licensed under the [MIT License](LICENSE)
(Copyright (c) 2025 Jinfeng Wang). Standard ROS 2 linter test files generated
by `ros2 pkg create` retain their original OSRF Apache-2.0 licenses — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
