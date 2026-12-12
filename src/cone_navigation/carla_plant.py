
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
        view: str | None = "chase",
        verify_cfg: dict | None = None,
        truth_xy_world=None,
        weights: str | None = None,
        show_window: bool = True,
        cone_map=None,
        show_rejected: bool = True,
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
        self._lidar_debug = os.environ.get("CONE_LIDAR_DEBUG") == "1"
        self._camera_debug = os.environ.get("CONE_CAMERA_DEBUG") == "1"

        if self._lidar_debug:
            self.lidar = LidarSensor(sess, ego)

        # RGB camera sensor
        self.camera = None

        if self._camera_debug:
            self.camera = CameraSensor(sess, ego)

        self.sync = None

        if self.camera is not None and self.lidar is not None:
            self.sync = SensorSync(
                self.camera,
                self.lidar
            )

        # Camera (YOLO) verification of the LiDAR targets, off the tick path
        self.verifier = None
        self.window = None
        self._last_submitted = -1
        self._show_rejected = show_rejected

        if verify_cfg is not None:
            self._start_verification(verify_cfg, truth_xy_world, weights, show_window, cone_map)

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




        control = carla.VehicleControl(
                throttle=cmd.throttle,
                steer=cmd.steer,
                brake=cmd.brake,
                hand_brake=False,
                reverse=self._reverse_gear
            )

        self.ego.apply_control(control)

        return {
            "throttle": cmd.throttle,
            "steer": cmd.steer,
            "brake": cmd.brake
        }

    def _start_verification(self, verify_cfg, truth_xy_world, weights, show_window, cone_map):

        from .config import PROJECT_ROOT
        from .cone_verification import (AsyncConeVerifier, LiveCameraWindow,
                                        VerifyConfig, build_detector)

        # Reuse the existing sensors; only spawn the ones that are not there yet
        if self.lidar is None:
            self.lidar = LidarSensor(self.sess, self.ego)
        if self.camera is None:
            self.camera = CameraSensor(self.sess, self.ego)

        try:
            fov = float(self.camera.sensor.attributes.get("fov", 90.0))
        except Exception:
            fov = 90.0

        # Load and warm the model now, while the simulation is paused,
        # so the first inference does not land in the middle of the run
        detector = build_detector(verify_cfg.get("detector"), PROJECT_ROOT, weights)
        print(f"[verify] YOLO loaded on {detector.describe_device()}; warming up ...")
        import numpy as np
        detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))

        self.verifier = AsyncConeVerifier(
            detector,
            VerifyConfig.from_config(verify_cfg),
            fov_deg=fov,
            truth_xy_world=truth_xy_world,
            log_every_s=float(verify_cfg.get("log_every_s", 1.0)),
            cone_map=cone_map,
        ).start()

        win = verify_cfg.get("window", {}) or {}
        if show_window and win.get("enabled", True):
            self.window = LiveCameraWindow(
                self._latest_camera_frame,
                self.verifier,
                max_fps=float(win.get("max_fps", 30)),
                scale=float(win.get("scale", 1.0)),
                show_rejected=self._show_rejected and bool(win.get("show_rejected", True)),
            ).start()

        print("[verify] camera verification of LiDAR targets running in the background")

    def _latest_camera_frame(self):

        try:
            frame, rgb, _ = self.camera.latest[-1]
        except IndexError:
            return None
        return frame, rgb

    def _submit_latest_pair(self):

        # Newest frame id present in both buffers; O(1) work on the tick path
        camera_frames = {item[0]: item for item in list(self.camera.latest)}
        lidar_frames = {item[0]: item for item in list(self.lidar.latest)}
        common = camera_frames.keys() & lidar_frames.keys()
        if not common:
            return
        frame = max(common)
        if frame <= self._last_submitted:
            return
        _, rgb, camera_transform = camera_frames[frame]
        _, points, lidar_transform = lidar_frames[frame]
        self.verifier.submit(frame, rgb, camera_transform, points, lidar_transform)
        self._last_submitted = frame

    def verification_summary(self) -> dict | None:

        return None if self.verifier is None else self.verifier.summary()

    def close(self):

        if self.window is not None:
            self.window.stop()
            self.window = None
        if self.verifier is not None:
            self.verifier.stop()

    def step(self):

        self.sess.tick()

        if self.verifier is not None:
            self._submit_latest_pair()

        # Saving debug files (PNG/NPZ) is slow, so it only happens when the
        # CONE_*_DEBUG variables asked for it, never just for verification
        if self.sync is not None:

            self.sync.capture()

        else:

            if self._lidar_debug:
                self.lidar.capture()

            if self._camera_debug:
                self.camera.capture()

        self._update_view()

    def _update_view(self):

        if self.view == "chase":
            self.sess.follow_spectator(self.ego)

    def collision_events(self) -> list:

        return self._events
