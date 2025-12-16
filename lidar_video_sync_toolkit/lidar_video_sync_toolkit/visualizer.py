#!/usr/bin/env python3
"""
Lidar Data Visualizer
Visualizes recorded lidar point cloud data using Open3D
"""

import sys
import os

# Handle conda/system Python conflicts
try:
    import open3d as o3d
except ImportError:
    # Try multiple locations for open3d
    search_paths = []
    
    # 1. User's local site-packages (where pip install --user puts packages)
    import glob as glob_module
    user_site_packages = glob_module.glob(os.path.expanduser('~/.local/lib/python*/site-packages'))
    search_paths.extend(user_site_packages)
    
    # 2. Conda base environment
    conda_base = os.path.expanduser('~/miniconda3')
    if not os.path.exists(conda_base):
        conda_base = os.path.expanduser('~/anaconda3')
    
    if os.path.exists(conda_base):
        conda_site_packages = glob_module.glob(f'{conda_base}/lib/python*/site-packages')
        search_paths.extend(conda_site_packages)
    
    # Add all found paths to sys.path
    for path in search_paths:
        if os.path.exists(path):
            sys.path.insert(0, path)
            print(f"Added site-packages to path: {path}")
    
    # Try importing again
    try:
        import open3d as o3d
        print("Successfully imported open3d!")
    except ImportError:
        print("ERROR: open3d not found!")
        print("\nPlease install open3d in your system Python:")
        print("  sudo pip3 install open3d")
        print("\nOr use the standalone visualizer:")
        print("  python3 ~/ros2-rosmaster/src/lidar_video_sync_toolkit/visualizer_standalone.py")
        sys.exit(1)

import numpy as np
import glob
from pathlib import Path


class LidarVisualizer:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.lidar_dir = os.path.join(data_dir, 'lidar')
        self.lidar_files = sorted(glob.glob(os.path.join(self.lidar_dir, '*.bin')))
        
        if not self.lidar_files:
            raise ValueError(f"No lidar files found in {self.lidar_dir}")
        
        print(f"Found {len(self.lidar_files)} lidar frames")
        
        # Visualization settings
        self.current_frame = 0
        self.playing = False
        self.point_size = 2.0
        self.color_mode = 'intensity'  # 'intensity', 'height', 'distance'
        
    def load_frame(self, frame_idx):
        """Load a single lidar frame"""
        if frame_idx < 0 or frame_idx >= len(self.lidar_files):
            return None
        
        filepath = self.lidar_files[frame_idx]
        points = np.fromfile(filepath, dtype=np.float32).reshape(-1, 4)
        
        return points
    
    def colorize_points(self, points):
        """Apply color based on current color mode"""
        xyz = points[:, :3]
        intensity = points[:, 3]
        
        if self.color_mode == 'intensity':
            # Normalize intensity to [0, 1]
            intensity_norm = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-6)
            colors = np.zeros((len(points), 3))
            colors[:, 0] = intensity_norm  # Red channel
            colors[:, 1] = intensity_norm  # Green channel
            colors[:, 2] = intensity_norm  # Blue channel
            
        elif self.color_mode == 'height':
            # Color by height (z-coordinate)
            z = xyz[:, 2]
            z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
            colors = np.zeros((len(points), 3))
            colors[:, 0] = 1.0 - z_norm  # Red for low
            colors[:, 2] = z_norm  # Blue for high
            
        elif self.color_mode == 'distance':
            # Color by distance from origin
            dist = np.linalg.norm(xyz, axis=1)
            dist_norm = (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            colors = np.zeros((len(points), 3))
            colors[:, 1] = 1.0 - dist_norm  # Green for close
            colors[:, 0] = dist_norm  # Red for far
        
        return colors
    
    def visualize(self):
        """Start interactive visualization"""
        print("\n" + "="*60)
        print("Lidar Visualizer Controls:")
        print("="*60)
        print("  Space    : Play/Pause animation")
        print("  N        : Next frame")
        print("  B        : Previous frame")
        print("  C        : Cycle color mode (intensity/height/distance)")
        print("  +/-      : Increase/Decrease point size")
        print("  R        : Reset view")
        print("  Q/Esc    : Quit")
        print("="*60)
        print()
        
        # Create visualizer
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="Lidar Data Visualizer", width=1280, height=720)
        
        # Create point cloud object
        pcd = o3d.geometry.PointCloud()
        
        # Load first frame
        points = self.load_frame(self.current_frame)
        if points is None:
            print("Error: Could not load first frame")
            return
        
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(self.colorize_points(points))
        
        vis.add_geometry(pcd)
        
        # Set up rendering options
        render_option = vis.get_render_option()
        render_option.point_size = self.point_size
        render_option.background_color = np.array([0, 0, 0])
        
        # Add coordinate frame
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
        vis.add_geometry(coord_frame)
        
        # Define key callbacks
        def next_frame(vis):
            self.current_frame = (self.current_frame + 1) % len(self.lidar_files)
            self.update_visualization(vis, pcd)
            return False
        
        def prev_frame(vis):
            self.current_frame = (self.current_frame - 1) % len(self.lidar_files)
            self.update_visualization(vis, pcd)
            return False
        
        def toggle_play(vis):
            self.playing = not self.playing
            print(f"{'Playing' if self.playing else 'Paused'}")
            return False
        
        def cycle_color_mode(vis):
            modes = ['intensity', 'height', 'distance']
            idx = modes.index(self.color_mode)
            self.color_mode = modes[(idx + 1) % len(modes)]
            print(f"Color mode: {self.color_mode}")
            self.update_visualization(vis, pcd)
            return False
        
        def increase_point_size(vis):
            self.point_size = min(10.0, self.point_size + 0.5)
            render_option = vis.get_render_option()
            render_option.point_size = self.point_size
            print(f"Point size: {self.point_size}")
            return False
        
        def decrease_point_size(vis):
            self.point_size = max(1.0, self.point_size - 0.5)
            render_option = vis.get_render_option()
            render_option.point_size = self.point_size
            print(f"Point size: {self.point_size}")
            return False
        
        # Register key callbacks
        vis.register_key_callback(ord('N'), next_frame)
        vis.register_key_callback(ord('B'), prev_frame)
        vis.register_key_callback(ord(' '), toggle_play)
        vis.register_key_callback(ord('C'), cycle_color_mode)
        vis.register_key_callback(ord('+'), increase_point_size)
        vis.register_key_callback(ord('='), increase_point_size)
        vis.register_key_callback(ord('-'), decrease_point_size)
        vis.register_key_callback(ord('_'), decrease_point_size)
        
        # Run visualization loop
        print(f"Frame {self.current_frame + 1}/{len(self.lidar_files)}")
        
        while True:
            if self.playing:
                self.current_frame = (self.current_frame + 1) % len(self.lidar_files)
                self.update_visualization(vis, pcd)
            
            if not vis.poll_events():
                break
            vis.update_renderer()
        
        vis.destroy_window()
    
    def update_visualization(self, vis, pcd):
        """Update point cloud with new frame"""
        points = self.load_frame(self.current_frame)
        if points is None:
            return
        
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(self.colorize_points(points))
        
        vis.update_geometry(pcd)
        
        print(f"\rFrame {self.current_frame + 1}/{len(self.lidar_files)} - "
              f"{len(points)} points - Color: {self.color_mode}   ", end='', flush=True)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize recorded lidar data')
    parser.add_argument('data_dir', nargs='?', 
                       default=os.path.expanduser('~/lidar_video_record'),
                       help='Directory containing recorded data (default: ~/lidar_video_record)')
    
    args = parser.parse_args()
    
    try:
        visualizer = LidarVisualizer(args.data_dir)
        visualizer.visualize()
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
