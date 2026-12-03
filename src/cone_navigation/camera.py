
"""Front-facing RGB camera for cone detection."""

from collections import deque
from pathlib import Path

import carla
import numpy as np
from PIL import Image


class CameraSensor:

    def __init__(self, sess, ego):

        self.latest = deque(maxlen=16)
        self.last_saved_frame = -1

        self.output_dir = Path("outputs/camera_debug")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create RGB camera
        bp = sess.blueprint("sensor.camera.rgb")

        bp.set_attribute("image_size_x", "1280")
        bp.set_attribute("image_size_y", "720")
        bp.set_attribute("fov", "90")
        bp.set_attribute("sensor_tick", "0.05")

        # Mount camera facing forward
        transform = carla.Transform(
            carla.Location(x=1.5, y=0.0, z=1.6)
        )

        self.sensor = sess.spawn(
            bp,
            transform,
            attach_to=ego
        )

        if self.sensor is None:
            raise RuntimeError("Could not spawn RGB camera")

        self.sensor.listen(self.callback)

        print("[Camera] RGB camera attached")

    def callback(self, data):

        # Convert CARLA BGRA image to RGB
        image = np.frombuffer(
            data.raw_data,
            dtype=np.uint8
        ).reshape(data.height, data.width, 4)

        rgb = image[:, :, :3][:, :, ::-1].copy()

        transform = np.array(
            data.transform.get_matrix(),
            dtype=float
        )

        self.latest.append(
            (data.frame, rgb, transform)
        )

    def capture(self):

        if not self.latest:
            return

        frame, rgb, transform = self.latest[-1]

        if (
            self.last_saved_frame >= 0
            and frame - self.last_saved_frame < 20
        ):
            return

        # Save RGB image
        Image.fromarray(rgb).save(
            self.output_dir / f"camera_{frame:06d}.png"
        )

        # Save camera position and frame number
        np.savez(
            self.output_dir / f"camera_{frame:06d}.npz",
            transform=transform,
            frame=frame
        )

        self.last_saved_frame = frame

        print(f"[Camera] Frame {frame} saved")
