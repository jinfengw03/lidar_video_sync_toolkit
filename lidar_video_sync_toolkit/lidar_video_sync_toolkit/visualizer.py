#!/usr/bin/env python3
"""
LiDAR Data Visualizer.

Visualizes recorded KITTI-style float32 ``[x, y, z, intensity]`` ``.bin`` point
clouds using Open3D.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

VALID_COLOR_MODES = ('intensity', 'height', 'distance')


def _import_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            'open3d is required for interactive visualization. '
            'Install it with: pip install open3d'
        ) from exc
    return o3d


class LidarVisualizer:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.lidar_dir = os.path.join(data_dir, 'lidar')
        self.lidar_files = sorted(glob.glob(os.path.join(self.lidar_dir, '*.bin')))

        if not self.lidar_files:
            raise ValueError(f'No lidar .bin files found in {self.lidar_dir}')

        print(f'Found {len(self.lidar_files)} lidar frames')

        self.current_frame = 0
        self.playing = False
        self.point_size = 2.0
        self.color_mode = 'intensity'

    def load_frame(self, frame_idx: int):
        """Load a single LiDAR frame as an ``(N, 4)`` float32 array."""
        if frame_idx < 0 or frame_idx >= len(self.lidar_files):
            return None

        filepath = self.lidar_files[frame_idx]
        raw = np.fromfile(filepath, dtype=np.float32)
        if raw.size % 4 != 0:
            raise ValueError(
                f'Malformed LiDAR binary {filepath}: float32 element count '
                f'{raw.size} is not divisible by 4 (expected x, y, z, intensity).'
            )
        return raw.reshape(-1, 4)

    def colorize_points(self, points: np.ndarray) -> np.ndarray:
        """Apply RGB coloring based on the active color mode."""
        if self.color_mode not in VALID_COLOR_MODES:
            raise ValueError(
                f'Unsupported color mode {self.color_mode!r}; expected one of {VALID_COLOR_MODES}'
            )
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(
                f'Expected Nx4 point cloud array, got shape {points.shape}'
            )
        if points.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)

        xyz = points[:, :3]
        intensity = points[:, 3]
        colors = np.zeros((len(points), 3), dtype=np.float64)

        if self.color_mode == 'intensity':
            intensity_norm = (intensity - intensity.min()) / (
                intensity.max() - intensity.min() + 1e-6
            )
            colors[:, 0] = intensity_norm
            colors[:, 1] = intensity_norm
            colors[:, 2] = intensity_norm
        elif self.color_mode == 'height':
            z = xyz[:, 2]
            z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
            colors[:, 0] = 1.0 - z_norm
            colors[:, 2] = z_norm
        elif self.color_mode == 'distance':
            dist = np.linalg.norm(xyz, axis=1)
            dist_norm = (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            colors[:, 1] = 1.0 - dist_norm
            colors[:, 0] = dist_norm

        return colors

    def visualize(self) -> None:
        """Start interactive Open3D visualization."""
        o3d = _import_open3d()

        print('\n' + '=' * 60)
        print('Lidar Visualizer Controls:')
        print('=' * 60)
        print('  Space    : Play/Pause animation')
        print('  N        : Next frame')
        print('  B        : Previous frame')
        print('  C        : Cycle color mode (intensity/height/distance)')
        print('  +/-      : Increase/Decrease point size')
        print('  Q/Esc    : Quit')
        print('=' * 60)
        print()

        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name='Lidar Data Visualizer', width=1280, height=720)

        pcd = o3d.geometry.PointCloud()
        points = self.load_frame(self.current_frame)
        if points is None:
            print('Error: Could not load first frame')
            vis.destroy_window()
            return
        if points.shape[0] == 0:
            print(f'Warning: First frame {self.lidar_files[self.current_frame]} is empty')

        pcd.points = o3d.utility.Vector3dVector(points[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(self.colorize_points(points))
        vis.add_geometry(pcd)

        render_option = vis.get_render_option()
        render_option.point_size = self.point_size
        render_option.background_color = np.array([0, 0, 0])

        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
        vis.add_geometry(coord_frame)

        def next_frame(vis):
            self.current_frame = (self.current_frame + 1) % len(self.lidar_files)
            self.update_visualization(vis, pcd, o3d)
            return False

        def prev_frame(vis):
            self.current_frame = (self.current_frame - 1) % len(self.lidar_files)
            self.update_visualization(vis, pcd, o3d)
            return False

        def toggle_play(vis):
            self.playing = not self.playing
            print('Playing' if self.playing else 'Paused')
            return False

        def cycle_color_mode(vis):
            idx = VALID_COLOR_MODES.index(self.color_mode)
            self.color_mode = VALID_COLOR_MODES[(idx + 1) % len(VALID_COLOR_MODES)]
            print(f'Color mode: {self.color_mode}')
            self.update_visualization(vis, pcd, o3d)
            return False

        def increase_point_size(vis):
            self.point_size = min(10.0, self.point_size + 0.5)
            vis.get_render_option().point_size = self.point_size
            print(f'Point size: {self.point_size}')
            return False

        def decrease_point_size(vis):
            self.point_size = max(1.0, self.point_size - 0.5)
            vis.get_render_option().point_size = self.point_size
            print(f'Point size: {self.point_size}')
            return False

        vis.register_key_callback(ord('N'), next_frame)
        vis.register_key_callback(ord('B'), prev_frame)
        vis.register_key_callback(ord(' '), toggle_play)
        vis.register_key_callback(ord('C'), cycle_color_mode)
        vis.register_key_callback(ord('+'), increase_point_size)
        vis.register_key_callback(ord('='), increase_point_size)
        vis.register_key_callback(ord('-'), decrease_point_size)
        vis.register_key_callback(ord('_'), decrease_point_size)

        print(f'Frame {self.current_frame + 1}/{len(self.lidar_files)}')
        while True:
            if self.playing:
                self.current_frame = (self.current_frame + 1) % len(self.lidar_files)
                self.update_visualization(vis, pcd, o3d)
            if not vis.poll_events():
                break
            vis.update_renderer()

        vis.destroy_window()

    def update_visualization(self, vis, pcd, o3d=None) -> None:
        """Update point cloud geometry with the current frame."""
        if o3d is None:
            o3d = _import_open3d()
        points = self.load_frame(self.current_frame)
        if points is None:
            return

        pcd.points = o3d.utility.Vector3dVector(points[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(self.colorize_points(points))
        vis.update_geometry(pcd)

        print(
            f'\rFrame {self.current_frame + 1}/{len(self.lidar_files)} - '
            f'{len(points)} points - Color: {self.color_mode}   ',
            end='',
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description='Visualize recorded lidar data')
    parser.add_argument(
        'data_dir',
        help='Session directory containing lidar/*.bin',
    )
    args = parser.parse_args()

    try:
        visualizer = LidarVisualizer(os.path.expanduser(args.data_dir))
        visualizer.visualize()
    except Exception as exc:
        print(f'Error: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
