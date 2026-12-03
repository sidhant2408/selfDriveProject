
"""LiDAR sensor acquisition and point cloud recording."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import carla
import numpy as np


class LidarSensor:

    def __init__(self, sess, ego):

        self.latest = deque(maxlen=16)
        self.last_saved_frame = -1
        self.sess = sess
        self.last_draw_frame = -1

        self.output_dir = Path("outputs/lidar_debug")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create a standard ray-cast LiDAR sensor
        bp = sess.blueprint("sensor.lidar.ray_cast")
        bp.set_attribute("channels", "128")
        bp.set_attribute("range", "60")
        bp.set_attribute("points_per_second", "2560000")
        bp.set_attribute("rotation_frequency", "20")
        bp.set_attribute("upper_fov", "5")
        bp.set_attribute("lower_fov", "-30")
        bp.set_attribute("sensor_tick", "0.05")

        if bp.has_attribute("dropoff_general_rate"):
            bp.set_attribute("dropoff_general_rate", "0.0")

        print("[LiDAR] Configuration: 128 channels, 2560000 points/sec")

        # Mount LiDAR above the vehicle
        transform = carla.Transform(
            carla.Location(x=0.0, y=0.0, z=2.0)
        )

        self.sensor = sess.spawn(
            bp,
            transform,
            attach_to=ego
        )

        if self.sensor is None:
            raise RuntimeError("Could not spawn LiDAR")

        self.sensor.listen(self.callback)
 

        print("[LiDAR] Sensor attached successfully")

    def callback(self, data):

        # Four values per point: X, Y, Z, intensity
        points = np.frombuffer(
            data.raw_data,
            dtype=np.float32
        ).reshape(-1, 4).copy()

        # Store measurement-time sensor transform
        transform = np.array(
            data.transform.get_matrix(),
            dtype=float
        )

        self.latest.append(
            (data.frame, points, transform)
        )

    def capture(self):

        if not self.latest:
            return

        frame, points, transform = self.latest[-1]
                # Visualize LiDAR inside CARLA
       # if frame - self.last_draw_frame >= 5:
           # self.visualize(points, transform)
         #   self.last_draw_frame = frame

        # Save approximately one scan per simulated second
        if (
            self.last_saved_frame >= 0
            and frame - self.last_saved_frame < 20
        ):
            return

        filename = (
            self.output_dir / f"lidar_{frame:06d}.npz"
        )

        np.savez(
            filename,
            points=points,
            transform=transform,
            frame=frame
        )

        self.last_saved_frame = frame

        print(
            f"[LiDAR] Frame {frame}: "
            f"{len(points)} points saved"
        )

    
    def visualize(self, points, transform):

        debug = self.sess.world.debug

        # Convert sensor points to world coordinates
        world_points = (
            points[:, :3] @ transform[:3, :3].T
            + transform[:3, 3]
        )

        # Mark LiDAR mounting position in red
        debug.draw_point(
            carla.Location(
                x=float(transform[0, 3]),
                y=float(transform[1, 3]),
                z=float(transform[2, 3])
            ),
            size=0.15,
            color=carla.Color(255, 0, 0),
            life_time=0.35
        )

        # Select points in front of the vehicle
        mask = (
            (points[:, 0] > 1)
            & (points[:, 0] < 50)
            & (np.abs(points[:, 1]) < 7)
        )

        visible = world_points[mask]

        # Potential low-height obstacles
        # Assumes road elevation is approximately 0 m
        low = (
            (visible[:, 2] > 0.08)
            & (visible[:, 2] < 0.90)
        )

        groups = [
            (visible[~low], carla.Color(0, 255, 0)),
            (visible[low], carla.Color(255, 165, 0))
        ]

        for group, color in groups:

            # Limit debug points to reduce rendering load
            stride = max(1, int(np.ceil(len(group) / 400)))

            for p in group[::stride]:

                debug.draw_point(
                    carla.Location(
                        x=float(p[0]),
                        y=float(p[1]),
                        z=float(p[2])
                    ),
                    size=0.09,
                    color=color,
                    life_time=0.35
                )

