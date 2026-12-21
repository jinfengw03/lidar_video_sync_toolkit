#!/usr/bin/env python3
"""Compatibility wrapper delegating to lidar_video_sync_toolkit.sync_and_export."""
from pathlib import Path
import sys

_PKG_ROOT = str(Path(__file__).resolve().parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from lidar_video_sync_toolkit.sync_and_export import main  # noqa: E402

if __name__ == "__main__":
    main()
