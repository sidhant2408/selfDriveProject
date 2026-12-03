"""Cones the planner can drive on: LiDAR targets that YOLO confirmed.

``VerifiedConeMap`` is fed by the ``AsyncConeVerifier`` worker thread. Each
verified frame, every LiDAR target labelled "cone" (YOLO box confidence above
``min_score``) is associated by nearest neighbour with a track in the world
frame (cones are static) and its position is averaged. A track becomes a
confirmed cone after ``min_hits`` confirmations, if confirmations make up at
least ``min_cone_ratio`` of the times the target was in view (cone + not cone).
Confirmed cones are latched: they stay in the map after they leave the camera
view, which the planner needs while the car drives past a cone beside it.

``VerifiedConeProvider`` has the same ``get_cones(ego)`` interface as
``GroundTruthConeProvider``. It only copies the current confirmed list under a
lock, so the planner never waits for YOLO.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from .frames import carla_to_map_xy
from .observations import ConeObservation


@dataclass(frozen=True)
class ConeMapConfig:
    gate_m: float = 0.5              # association radius (closure cones stand ~0.9 m apart)
    min_hits: int = 3                # YOLO confirmations before the planner sees the cone
    min_score: float = 0.4           # YOLO box confidence needed for a confirmation
    min_cone_ratio: float = 0.5      # confirmations / times in view
    tentative_timeout_frames: int = 40   # drop an unconfirmed track not confirmed again within this
    range_bias_m: float = 0.10       # LiDAR sees the near face: push the centre away from the sensor
    cone_size_m: float = 0.48        # footprint given to the planner (scenario default, upright)

    @classmethod
    def from_config(cls, d: dict | None) -> "ConeMapConfig":
        d = d or {}
        kw = {}
        for k, typ in (("gate_m", float), ("min_hits", int), ("min_score", float), ("min_cone_ratio", float),
                       ("tentative_timeout_frames", int), ("range_bias_m", float), ("cone_size_m", float)):
            if k in d:
                kw[k] = typ(d[k])
        return cls(**kw)


@dataclass
class _Track:
    tid: int
    sum_xy: np.ndarray
    sum_w: float
    cone_hits: int
    reject_hits: int
    last_cone_frame: int
    confirmed: bool = False

    @property
    def xy(self) -> np.ndarray:
        return self.sum_xy / self.sum_w


class VerifiedConeMap:
    def __init__(self, cfg: ConeMapConfig = ConeMapConfig()):
        self.cfg = cfg
        self.tracks: list[_Track] = []
        self._next = 1
        self._lock = threading.Lock()
        self._confirmed: list[ConeObservation] = []

    def update(self, res) -> None:
        """Called from the verifier worker with a ``VerificationResult``."""
        cfg = self.cfg
        sensor = np.asarray(res.sensor_xy_world, float)
        for t in res.targets:
            if t.status == "unseen":
                continue
            xy = np.asarray(t.centroid_world[:2], float)
            ray = xy - sensor
            n = np.linalg.norm(ray)
            if n > 1e-6:
                xy = xy + ray / n * cfg.range_bias_m
            score = res.detections[t.det_index].score if t.status == "cone" else 0.0
            is_cone = t.status == "cone" and score >= cfg.min_score
            track = self._nearest(xy)
            if track is None:
                if not is_cone:
                    continue            # a rejected target never starts a track
                w = 1.0 / max(t.range_m, 1.0)
                self.tracks.append(_Track(self._next, xy * w, w, 1, 0, res.frame))
                self._next += 1
                continue
            if is_cone:
                w = 1.0 / max(t.range_m, 1.0)   # near observations are more accurate
                track.sum_xy += xy * w
                track.sum_w += w
                track.cone_hits += 1
                track.last_cone_frame = res.frame
            else:
                track.reject_hits += 1
        for tr in self.tracks:
            if not tr.confirmed and tr.cone_hits >= cfg.min_hits and \
                    tr.cone_hits >= cfg.min_cone_ratio * (tr.cone_hits + tr.reject_hits):
                tr.confirmed = True        # latched
        self.tracks = [tr for tr in self.tracks
                       if tr.confirmed or res.frame - tr.last_cone_frame <= cfg.tentative_timeout_frames]
        out = []
        for tr in self.tracks:
            if tr.confirmed:
                x, y = carla_to_map_xy(float(tr.xy[0]), float(tr.xy[1]))
                out.append(ConeObservation(f"v{tr.tid}", x, y, 0.0, "upright", cfg.cone_size_m, cfg.cone_size_m))
        with self._lock:
            self._confirmed = out

    def _nearest(self, xy: np.ndarray) -> _Track | None:
        best, best_d = None, self.cfg.gate_m
        for tr in self.tracks:
            d = float(np.hypot(*(tr.xy - xy)))
            if d < best_d:
                best, best_d = tr, d
        return best

    def confirmed(self) -> list[ConeObservation]:
        with self._lock:
            return [ConeObservation(c.cone_id, c.x, c.y, c.yaw, c.state, c.length, c.width)
                    for c in self._confirmed]


class VerifiedConeProvider:
    """Drop-in for ``GroundTruthConeProvider``: cones = YOLO-confirmed LiDAR targets."""

    def __init__(self, cone_map: VerifiedConeMap):
        self.cone_map = cone_map

    def get_cones(self, ego_state=None) -> list[ConeObservation]:
        return self.cone_map.confirmed()


def compare_with_truth(detected: list[ConeObservation], truth: list[ConeObservation], gate_m: float = 1.0) -> dict:
    """EVALUATION ONLY: greedy nearest-neighbour match of the final cone map to the true cones."""
    pairs = sorted((float(np.hypot(d.x - t.x, d.y - t.y)), i, j)
                   for i, d in enumerate(detected) for j, t in enumerate(truth))
    ud, ut, errs = set(), set(), []
    for dist, i, j in pairs:
        if dist > gate_m or i in ud or j in ut:
            continue
        ud.add(i); ut.add(j); errs.append(dist)
    tp = len(errs)
    return {"map_cones": len(detected), "true_cones": len(truth), "matched": tp,
            "false_cones": len(detected) - tp, "missed_cones": len(truth) - tp,
            "pos_err_mean_m": round(float(np.mean(errs)), 3) if errs else None,
            "pos_err_max_m": round(float(np.max(errs)), 3) if errs else None}
