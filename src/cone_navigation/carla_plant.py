
"""CARLA plant: the controller is the only command source (no autopilot / TM)."""

from __future__ import annotations

import os
import carla
from .sensor_sync import SensorSync

from .actuation import ActuatorMapper
from .carla_session import CarlaSession
from .carla_world import read_ego_state
from .lidar import LidarSensor
from .camera import CameraSensor


class CarlaPlant:

    name = "carla"

    def __init__(
        self,
        sess: CarlaSession,
        ego,
        mapper: ActuatorMapper,
        view: str | None = "chase"
    ):

        self.sess = sess
        self.ego = ego
        self.mapper = mapper
        self.view = view

        # Collision sensor
        self._events: list[str] = []

        bp = sess.blueprint("sensor.other.collision")

        self.collision_sensor = sess.spawn(
            bp,
            carla.Transform(),
            attach_to=ego
        )

        self.collision_sensor.listen(
            lambda e: self._events.append(
                f"frame {e.frame}: {e.other_actor.type_id}"
            )
        )

        self._last = None

        # LiDAR sensor
        self.lidar = None

        if os.environ.get("CONE_LIDAR_DEBUG") == "1":
            self.lidar = LidarSensor(sess, ego)

        # RGB camera sensor
        self.camera = None

        if os.environ.get("CONE_CAMERA_DEBUG") == "1":
            self.camera = CameraSensor(sess, ego)

        self.sync = None

        if self.camera is not None and self.lidar is not None:
            self.sync = SensorSync(
                self.camera,
                self.lidar
            )
        mapper.reset()
        self._update_view()

    def state(self):

        self._last = read_ego_state(
            self.sess,
            self.ego
        )

        return self._last

    def apply(
        self,
        accel: float,
        delta: float,
        v_next: float | None = None
    ) -> dict:

        v_now = (
            self._last.speed_mps
            if self._last else 0.0
        )

        cmd = self.mapper.to_command(
            accel,
            delta,
            v_now,
            v_next
        )

        self.ego.apply_control(
            carla.VehicleControl(
                throttle=cmd.throttle,
                steer=cmd.steer,
                brake=cmd.brake,
                hand_brake=False,
                reverse=False
            )
        )

        return {
            "throttle": cmd.throttle,
            "steer": cmd.steer,
            "brake": cmd.brake
        }

    def step(self):

        self.sess.tick()

        if self.sync is not None:

            self.sync.capture()

        else:

            if self.lidar is not None:
                self.lidar.capture()

            if self.camera is not None:
                self.camera.capture()

        self._update_view()

    def _update_view(self):

        if self.view == "chase":
            self.sess.follow_spectator(self.ego)

    def collision_events(self) -> list:

        return self._events
