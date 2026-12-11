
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
        self._reverse_gear = False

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

    # def apply(
    #     self,
    #     accel: float,
    #     delta: float,
    #     v_next: float | None = None, 
    #     reverse: bool = False,
    # ) -> dict:

    #     v_now = (
    #         self._last.speed_mps
    #         if self._last else 0.0
    #     )

    #     cmd = self.mapper.to_command(
    #         accel,
    #         delta,
    #         v_now,
    #         v_next
    #     )

    #     self.ego.apply_control(
    #         carla.VehicleControl(
    #             throttle=cmd.throttle,
    #             steer=cmd.steer,
    #             brake=cmd.brake,
    #             hand_brake=False,
    #             reverse=reverse
    #         )
    #     )

    #     return {
    #         "throttle": cmd.throttle,
    #         "steer": cmd.steer,
    #         "brake": cmd.brake
    #     }

    def apply(
        self,
        accel: float,
        delta: float,
        v_next: float | None = None,
        reverse: bool = False,
        reverse_launch: bool = False,
    ) -> dict:

        v_now = (
            self._last.speed_mps
            if self._last is not None
            else 0.0
        )

        requested_reverse = bool(reverse)

        # Do not change gear while the vehicle is moving.
        # Hold the current gear and brake until nearly stationary.
        gear_change_requested = (
            requested_reverse != self._reverse_gear
        )

        if gear_change_requested and abs(v_now) > 0.10:

            self.ego.apply_control(
                carla.VehicleControl(
                    throttle=0.0,
                    steer=0.0,
                    brake=1.0,
                    hand_brake=False,
                    reverse=self._reverse_gear
                )
            )

            return {
                "throttle": 0.0,
                "steer": 0.0,
                "brake": 1.0
            }

        # Change gear only after the vehicle has nearly stopped.
        if gear_change_requested:
            self._reverse_gear = requested_reverse

        # Generate the appropriate gear-dependent actuator command.
        cmd = self.mapper.to_command(
            accel=accel,
            delta=delta,
            v_now=v_now,
            v_next=v_next,
            reverse=reverse,
            reverse_launch = reverse_launch,
        )

        # self.ego.apply_control(
        #     carla.VehicleControl(
        #         throttle=cmd.throttle,
        #         steer=cmd.steer,
        #         brake=cmd.brake,
        #         hand_brake=False,
        #         reverse=self._reverse_gear
        #     )
        # )

        # return {
        #     "throttle": cmd.throttle,
        #     "steer": cmd.steer,
        #     "brake": cmd.brake
        # }


        control = carla.VehicleControl(
                throttle=cmd.throttle,
                steer=cmd.steer,
                brake=cmd.brake,
                hand_brake=False,
                reverse=self._reverse_gear
            )

        self.ego.apply_control(control)

        # Diagnostic: capture reverse commands when the vehicle is
        # stopped or moving very slowly.
        if self._reverse_gear and abs(v_now) < 0.20:
            transform = self.ego.get_transform()
            velocity = self.ego.get_velocity()
            applied = self.ego.get_control()

            print(
                f"[CARLA ACTUATION DEBUG] "
                f"gear_reverse={self._reverse_gear} "
                f"accel_in={accel:+.3f} "
                f"a_effective={cmd.a_effective:+.3f} "
                f"v_now={v_now:+.3f} "
                f"v_next={v_next} "
                f"throttle={cmd.throttle:.3f} "
                f"brake={cmd.brake:.3f} "
                f"steer={cmd.steer:+.3f} "
                f"applied_throttle={applied.throttle:.3f} "
                f"applied_brake={applied.brake:.3f} "
                f"applied_reverse={applied.reverse} "
                f"x={transform.location.x:.3f} "
                f"y={transform.location.y:.3f} "
                f"yaw={transform.rotation.yaw:.2f} "
                f"vx={velocity.x:.3f} "
                f"vy={velocity.y:.3f}"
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
