
"""Synchronize RGB camera and LiDAR measurements."""

from pathlib import Path

import numpy as np
from PIL import Image


class SensorSync:

    def __init__(self, camera, lidar):

        self.camera = camera
        self.lidar = lidar

        self.last_frame = -1
        self.saved_pairs = 0

        self.camera_dir = Path("outputs/camera_debug")
        self.lidar_dir = Path("outputs/lidar_debug")

        self.camera_dir.mkdir(
            parents=True, exist_ok=True
        )

        self.lidar_dir.mkdir(
            parents=True, exist_ok=True
        )

        print("[Sync] Camera-LiDAR synchronization enabled")

    def capture(self):

        # Copy buffered camera measurements
        camera_frames = {
            item[0]: item
            for item in self.camera.latest.copy()
        }

        # Copy buffered LiDAR measurements
        lidar_frames = {
            item[0]: item
            for item in self.lidar.latest.copy()
        }

        # Find identical simulation frame IDs
        common = (
            camera_frames.keys()
            & lidar_frames.keys()
        )

        if not common:
            return

        frame = max(common)

        # Save approximately once per simulated second
        if (
            self.last_frame >= 0
            and frame - self.last_frame < 20
        ):
            return

        _, rgb, camera_transform = camera_frames[frame]

        _, points, lidar_transform = lidar_frames[frame]

        # Save camera image
        Image.fromarray(rgb).save(
            self.camera_dir / f"camera_{frame:06d}.png"
        )

        # Save camera calibration metadata
        np.savez(
            self.camera_dir / f"camera_{frame:06d}.npz",
            frame=frame,
            transform=camera_transform,
            width=rgb.shape[1],
            height=rgb.shape[0],
            fov=90.0
        )

        # Save matching LiDAR measurement
        np.savez(
            self.lidar_dir / f"lidar_{frame:06d}.npz",
            frame=frame,
            points=points,
            transform=lidar_transform
        )

        self.last_frame = frame
        self.saved_pairs += 1

        print(
            f"[Sync] Frame {frame}: "
            f"Camera + {len(points)} LiDAR points | "
            f"Pairs saved: {self.saved_pairs}"
        )
