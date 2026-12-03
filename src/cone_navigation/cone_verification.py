"""Camera (YOLO) verification of the LiDAR targets.

The LiDAR side is the existing ``LidarSensor`` (lidar.py): this module only reads
its buffered sweeps. Each sweep goes through the same steps the LiDAR debug
tools already use (ground height from the road strip ahead, keep points
0.08-1.0 m above it, see ``LidarSensor.visualize`` / ``scripts/visualize_lidar.py``),
the remaining points are grouped into small targets, and every target is
projected into the front camera with the same pinhole model as
``scripts/project_lidar.py``. A target is confirmed as a cone when most of its
projected points fall inside a YOLO cone box.

Nothing here runs on the simulation tick. ``AsyncConeVerifier`` runs YOLO and the
matching in a worker thread on the newest synchronised camera + LiDAR pair and
silently drops older pairs, so a slow detector lowers the verification rate but
never stalls ``world.tick()``. ``LiveCameraWindow`` shows the front camera with
the latest boxes in its own thread.

The planner is unchanged: it still uses ground-truth cones. This module only
labels what the LiDAR sees, and (evaluation only) checks the labels against the
ground-truth cone positions.

No ``carla`` import: everything here works on numpy arrays and is unit-tested
offline. ``ultralytics`` and ``cv2`` are imported lazily.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

LIDAR_MOUNT_Z_M = 2.0    # LidarSensor mounts the LiDAR 2.0 m above the actor origin


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class VerifyConfig:
    # LiDAR targets (sensor frame: x forward, y right, z up, metres)
    min_x_m: float = 2.0
    max_x_m: float = 40.0
    max_abs_y_m: float = 6.0
    min_height_m: float = 0.08
    max_height_m: float = 1.0
    cell_m: float = 0.25            # grid cell for grouping target points
    min_points: int = 3
    max_extent_m: float = 1.2       # wider groups are kerbs, walls, cars: not targets
    # camera matching
    min_fraction_in_box: float = 0.5
    box_margin_px: float = 6.0
    min_projected_points: int = 2
    # evaluation only
    truth_match_radius_m: float = 0.75

    @classmethod
    def from_config(cls, d: dict | None) -> "VerifyConfig":
        d = d or {}
        t = d.get("lidar_targets", {}) or {}
        m = d.get("matching", {}) or {}
        kw = {}
        for k in ("min_x_m", "max_x_m", "max_abs_y_m", "min_height_m", "max_height_m",
                  "cell_m", "max_extent_m"):
            if k in t:
                kw[k] = float(t[k])
        if "min_points" in t:
            kw["min_points"] = int(t["min_points"])
        if "min_fraction_in_box" in m:
            kw["min_fraction_in_box"] = float(m["min_fraction_in_box"])
        if "box_margin_px" in m:
            kw["box_margin_px"] = float(m["box_margin_px"])
        if "min_projected_points" in m:
            kw["min_projected_points"] = int(m["min_projected_points"])
        if "truth_match_radius_m" in d:
            kw["truth_match_radius_m"] = float(d["truth_match_radius_m"])
        return cls(**kw)


# ------------------------------------------------------------------------- detector
@dataclass(frozen=True)
class Detection:
    """One 2D box in pixels: (x1, y1) top-left, (x2, y2) bottom-right."""
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str

    def contains(self, uv: np.ndarray, margin_px: float = 0.0) -> np.ndarray:
        return ((uv[:, 0] >= self.x1 - margin_px) & (uv[:, 0] <= self.x2 + margin_px) &
                (uv[:, 1] >= self.y1 - margin_px) & (uv[:, 1] <= self.y2 + margin_px))


class ConeDetector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[Detection]: ...


class YoloConeDetector:
    """Ultralytics YOLO ``.pt`` (e.g. the Roboflow cone model) filtered to cone classes.

    Same detector as the selfDriveProject-carla-0.10.0 perception package.
    image_bgr: HxWx3 uint8 BGR, which is what ultralytics expects for numpy input.
    """

    def __init__(self, weights_path: str | Path, cone_classes: Sequence[str] = ("cone",),
                 conf_threshold: float = 0.35, iou_threshold: float = 0.5, image_size: int = 640,
                 device: str | None = None, half: bool = False):
        path = Path(weights_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"YOLO weights not found at '{path}'. Copy cone_yolo.pt (the Roboflow cone model) "
                "into models/, or pass --weights PATH, or set cone_verification.detector.weights_path.")
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("--verify-cones needs: pip install ultralytics "
                              "(install the CUDA build of torch first to run on the GPU)") from e
        self.model = YOLO(str(path))
        self.names: dict[int, str] = dict(self.model.names)
        wanted = {c.lower() for c in cone_classes}
        self.cone_ids = {i for i, n in self.names.items() if n.lower() in wanted}
        if not self.cone_ids:
            if len(self.names) == 1:
                self.cone_ids = set(self.names)
                print(f"[verify] model has one class {list(self.names.values())}; treating it as 'cone'")
            else:
                raise ValueError(f"None of the cone classes {sorted(wanted)} are in the model's classes "
                                 f"{sorted(self.names.values())}; set cone_verification.detector.cone_classes")
        self.conf, self.iou, self.imgsz = conf_threshold, iou_threshold, image_size
        self.device, self.half = device, half

    def describe_device(self) -> str:
        if self.device:
            return str(self.device)
        try:
            import torch
            if torch.cuda.is_available():
                return f"cuda ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass
        return "cpu"

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        kw = {"conf": self.conf, "iou": self.iou, "imgsz": self.imgsz, "verbose": False}
        if self.device:
            kw["device"] = self.device
        if self.half:
            kw["half"] = True
        res = self.model.predict(image_bgr, **kw)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        return [Detection(*map(float, b), float(c), self.names[k])
                for b, c, k in zip(xyxy, conf, cls) if k in self.cone_ids]


def build_detector(det_cfg: dict | None, project_root: Path, weights_override: str | None = None
                   ) -> YoloConeDetector:
    d = det_cfg or {}
    wp = Path(weights_override or str(d.get("weights_path", "models/cone_yolo.pt"))).expanduser()
    if not wp.is_absolute():
        cwd_path = Path.cwd() / wp
        wp = cwd_path if (weights_override and cwd_path.is_file()) else project_root / wp
    return YoloConeDetector(wp, d.get("cone_classes", ["cone"]), float(d.get("conf_threshold", 0.35)),
                            float(d.get("iou_threshold", 0.5)), int(d.get("image_size", 640)),
                            d.get("device") or None, bool(d.get("half", False)))


# ---------------------------------------------------------------------- LiDAR targets
def estimate_ground_z(points_sensor: np.ndarray, fallback_z: float) -> float:
    """Road height in the sensor frame: median z of the strip straight ahead
    (as scripts/visualize_lidar.py does), else a low percentile nearby."""
    x, y, z = points_sensor[:, 0], points_sensor[:, 1], points_sensor[:, 2]
    strip = (x > 7) & (x < 20) & (np.abs(y) < 1.5)
    if np.count_nonzero(strip) >= 20:
        return float(np.median(z[strip]))
    near = (x > 2) & (x < 20) & (np.abs(y) < 4)
    if np.count_nonzero(near) >= 20:
        return float(np.percentile(z[near], 5))
    return fallback_z


def candidate_mask(points_sensor: np.ndarray, ground_z: float, cfg: VerifyConfig) -> np.ndarray:
    x, y, z = points_sensor[:, 0], points_sensor[:, 1], points_sensor[:, 2]
    h = z - ground_z
    return ((x > cfg.min_x_m) & (x < cfg.max_x_m) & (np.abs(y) < cfg.max_abs_y_m) &
            (h > cfg.min_height_m) & (h < cfg.max_height_m))


def group_points(xy: np.ndarray, cell_m: float) -> list[np.ndarray]:
    """Group points whose grid cells touch (8-neighbourhood). Returns index arrays."""
    if len(xy) == 0:
        return []
    cells = np.floor(xy / cell_m).astype(np.int64)
    uniq, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    index = {(int(a), int(b)): i for i, (a, b) in enumerate(uniq)}
    label = np.full(len(uniq), -1, dtype=np.int64)
    n_groups = 0
    for start in range(len(uniq)):
        if label[start] >= 0:
            continue
        label[start] = n_groups
        stack = [start]
        while stack:
            c = stack.pop()
            cx, cy = int(uniq[c, 0]), int(uniq[c, 1])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    j = index.get((cx + dx, cy + dy))
                    if j is not None and label[j] < 0:
                        label[j] = n_groups
                        stack.append(j)
        n_groups += 1
    point_label = label[inverse]
    order = np.argsort(point_label, kind="stable")
    splits = np.flatnonzero(np.diff(point_label[order])) + 1
    return np.split(order, splits)


# ------------------------------------------------------------------------ projection
def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def project_world_to_image(world_pts: np.ndarray, T_camera: np.ndarray, width: int, height: int,
                           fov_deg: float):
    """World points -> (uv (N, 2), depth (N,), valid (N,)). Same model as scripts/project_lidar.py."""
    cam = transform(np.linalg.inv(T_camera), world_pts)        # UE camera frame: x fwd, y right, z up
    depth = cam[:, 0]
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        u = width / 2.0 + f * cam[:, 1] / depth
        v = height / 2.0 - f * cam[:, 2] / depth
    valid = (depth > 0.1) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.stack([u, v], axis=1), depth, valid


# --------------------------------------------------------------------------- matching
@dataclass
class LidarTarget:
    target_id: int
    centroid_world: np.ndarray       # CARLA world frame (x, y, z)
    range_m: float
    n_points: int
    extent_m: float
    points_sensor: np.ndarray        # the target's LiDAR points, sensor frame (K, 3)
    uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # projected, inside the image
    status: str = "unseen"           # cone | not_cone | unseen (outside the camera view)
    fraction_in_box: float = 0.0
    det_index: int | None = None
    near_true_cone: bool | None = None   # evaluation only

    @property
    def uv_box(self):
        if len(self.uv) == 0:
            return None
        return (float(self.uv[:, 0].min()), float(self.uv[:, 1].min()),
                float(self.uv[:, 0].max()), float(self.uv[:, 1].max()))


def extract_targets(points: np.ndarray, T_lidar: np.ndarray, cfg: VerifyConfig) -> list[LidarTarget]:
    """LiDAR sweep (sensor frame, N x 3/4) -> small above-ground targets."""
    xyz = np.asarray(points[:, :3], dtype=float)
    ground = estimate_ground_z(xyz, fallback_z=-LIDAR_MOUNT_Z_M)
    cand = xyz[candidate_mask(xyz, ground, cfg)]
    targets = []
    for idx in group_points(cand[:, :2], cfg.cell_m):
        if len(idx) < cfg.min_points:
            continue
        pts = cand[idx]
        span = pts[:, :2].max(axis=0) - pts[:, :2].min(axis=0)
        extent = float(np.hypot(*span))
        if extent > cfg.max_extent_m:
            continue
        c_sensor = pts.mean(axis=0)
        targets.append(LidarTarget(
            target_id=len(targets),
            centroid_world=transform(T_lidar, c_sensor[None])[0],
            range_m=float(np.hypot(c_sensor[0], c_sensor[1])),
            n_points=len(idx), extent_m=extent, points_sensor=pts,
        ))
    return targets


def verify_targets(points: np.ndarray, T_lidar: np.ndarray, T_camera: np.ndarray, width: int, height: int,
                   fov_deg: float, detections: Sequence[Detection], cfg: VerifyConfig,
                   truth_xy_world: np.ndarray | None = None) -> tuple[list[LidarTarget], list[int]]:
    """Label every LiDAR target cone / not_cone / unseen. Also returns the indices of
    YOLO boxes that no LiDAR target fell into (camera-only detections)."""
    targets = extract_targets(points, T_lidar, cfg)
    used = set()
    for t in targets:
        uv, _, valid = project_world_to_image(transform(T_lidar, t.points_sensor), T_camera, width, height, fov_deg)
        t.uv = uv[valid]
        if len(t.uv) < cfg.min_projected_points:
            t.status = "unseen"
        else:
            best, best_i = 0.0, None
            for i, d in enumerate(detections):
                frac = float(np.mean(d.contains(t.uv, cfg.box_margin_px)))
                if frac > best:
                    best, best_i = frac, i
            t.fraction_in_box = best
            if best >= cfg.min_fraction_in_box:
                t.status, t.det_index = "cone", best_i
                used.add(best_i)
            else:
                t.status = "not_cone"
        if truth_xy_world is not None and len(truth_xy_world):
            dist = np.hypot(truth_xy_world[:, 0] - t.centroid_world[0], truth_xy_world[:, 1] - t.centroid_world[1])
            t.near_true_cone = bool(dist.min() < cfg.truth_match_radius_m)
    camera_only = [i for i in range(len(detections)) if i not in used]
    return targets, camera_only


# ------------------------------------------------------------------------ async worker
@dataclass
class VerificationResult:
    frame: int
    targets: list[LidarTarget]
    detections: list[Detection]
    camera_only: list[int]
    yolo_ms: float
    total_ms: float
    image_size: tuple[int, int]
    sensor_xy_world: tuple[float, float] = (0.0, 0.0)   # LiDAR position at measurement time
    wall_time: float = field(default_factory=time.perf_counter)

    def counts(self) -> dict:
        c = {"cone": 0, "not_cone": 0, "unseen": 0}
        for t in self.targets:
            c[t.status] += 1
        return c


class AsyncConeVerifier:
    """Runs YOLO + LiDAR matching in a background thread on the newest pair.

    ``submit`` only stores references (O(1)), so the simulation loop never waits.
    A pair submitted while the worker is busy replaces the previous waiting pair.
    """

    def __init__(self, detector: ConeDetector, cfg: VerifyConfig, fov_deg: float = 90.0,
                 truth_xy_world: np.ndarray | None = None, log_every_s: float = 1.0, cone_map=None):
        self.detector, self.cfg, self.fov_deg = detector, cfg, fov_deg
        self.truth_xy_world = None if truth_xy_world is None else np.asarray(truth_xy_world, float).reshape(-1, 2)
        self.log_every_s = log_every_s
        self.cone_map = cone_map        # VerifiedConeMap fed with every result (drives the planner)
        self._cv = threading.Condition()
        self._pending = None
        self._latest: VerificationResult | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._last_log = 0.0
        self.submitted = 0
        self.processed = 0
        self.dropped = 0
        self.errors = 0
        self.target_rows: list[dict] = []
        self.frame_rows: list[dict] = []

    # lifecycle
    def start(self) -> "AsyncConeVerifier":
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="cone-verifier", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout_s: float = 2.0):
        with self._cv:
            self._running = False
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout_s)

    # producer side (simulation thread)
    def submit(self, frame: int, rgb: np.ndarray, T_camera: np.ndarray, points: np.ndarray, T_lidar: np.ndarray):
        with self._cv:
            if self._pending is not None:
                self.dropped += 1
            self._pending = (frame, rgb, T_camera, points, T_lidar)
            self.submitted += 1
            self._cv.notify()

    def latest(self) -> VerificationResult | None:
        return self._latest

    # worker
    def _loop(self):
        while True:
            with self._cv:
                while self._running and self._pending is None:
                    self._cv.wait(0.5)
                if not self._running:
                    return
                item, self._pending = self._pending, None
            try:
                self._process(*item)
            except Exception as e:      # keep the simulation alive whatever the model does
                self.errors += 1
                if self.errors <= 3:
                    print(f"[verify] WARNING: verification failed on frame {item[0]}: {e!r}")

    def process_now(self, frame, rgb, T_camera, points, T_lidar) -> VerificationResult:
        """Synchronous variant (tests, offline replays)."""
        return self._process(frame, rgb, T_camera, points, T_lidar)

    def _process(self, frame, rgb, T_camera, points, T_lidar) -> VerificationResult:
        t0 = time.perf_counter()
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        dets = self.detector.detect(bgr)
        t1 = time.perf_counter()
        h, w = rgb.shape[:2]
        targets, camera_only = verify_targets(points, T_lidar, T_camera, w, h, self.fov_deg, dets,
                                              self.cfg, self.truth_xy_world)
        t2 = time.perf_counter()
        res = VerificationResult(frame, targets, dets, camera_only, (t1 - t0) * 1e3, (t2 - t0) * 1e3, (w, h),
                                 (float(T_lidar[0, 3]), float(T_lidar[1, 3])))
        if self.cone_map is not None:
            self.cone_map.update(res)
        self._latest = res
        self.processed += 1
        self._record(res)
        return res

    def _record(self, res: VerificationResult):
        c = res.counts()
        self.frame_rows.append({"frame": res.frame, "lidar_targets": len(res.targets), **c,
                                "yolo_boxes": len(res.detections), "camera_only_boxes": len(res.camera_only),
                                "yolo_ms": round(res.yolo_ms, 1), "total_ms": round(res.total_ms, 1)})
        for t in res.targets:
            self.target_rows.append({"frame": res.frame, "target": t.target_id,
                                     "x_world": round(float(t.centroid_world[0]), 3),
                                     "y_world": round(float(t.centroid_world[1]), 3),
                                     "range_m": round(t.range_m, 2), "points": t.n_points,
                                     "extent_m": round(t.extent_m, 2), "status": t.status,
                                     "fraction_in_box": round(t.fraction_in_box, 2),
                                     "near_true_cone": t.near_true_cone})
        now = time.perf_counter()
        if now - self._last_log >= self.log_every_s:
            self._last_log = now
            print(f"[verify] frame {res.frame}: {len(res.targets)} lidar targets -> {c['cone']} cone, "
                  f"{c['not_cone']} not cone, {c['unseen']} out of view | {len(res.detections)} YOLO boxes "
                  f"({len(res.camera_only)} camera-only) | yolo {res.yolo_ms:.0f} ms, total {res.total_ms:.0f} ms "
                  f"| dropped {self.dropped}"
                  + ("" if self.cone_map is None else f" | {len(self.cone_map.confirmed())} cones in planner map"))

    def summary(self) -> dict:
        s = {"pairs_submitted": self.submitted, "pairs_verified": self.processed,
             "pairs_dropped_while_busy": self.dropped, "errors": self.errors}
        if self.frame_rows:
            ms = np.array([r["yolo_ms"] for r in self.frame_rows])
            s.update({"yolo_ms_mean": round(float(ms.mean()), 1),
                      "yolo_ms_p95": round(float(np.percentile(ms, 95)), 1)})
        seen = [r for r in self.target_rows if r["status"] != "unseen"]
        s["target_observations_in_view"] = len(seen)
        s["confirmed_cone"] = sum(r["status"] == "cone" for r in seen)
        s["not_cone"] = sum(r["status"] == "not_cone" for r in seen)
        if self.truth_xy_world is not None:     # evaluation only
            tp = sum(r["status"] == "cone" and r["near_true_cone"] for r in seen)
            fp = sum(r["status"] == "cone" and not r["near_true_cone"] for r in seen)
            fn = sum(r["status"] == "not_cone" and r["near_true_cone"] for r in seen)
            tn = sum(r["status"] == "not_cone" and not r["near_true_cone"] for r in seen)
            s.update({"eval_true_cone_confirmed": tp, "eval_non_cone_confirmed": fp,
                      "eval_true_cone_rejected": fn, "eval_non_cone_rejected": tn,
                      "eval_precision": round(tp / (tp + fp), 3) if tp + fp else None,
                      "eval_recall": round(tp / (tp + fn), 3) if tp + fn else None})
        return s


# --------------------------------------------------------------------------- display
GREEN, RED, ORANGE, GREY, WHITE = (60, 200, 60), (50, 50, 230), (0, 165, 255), (160, 160, 160), (255, 255, 255)


def draw_overlay(img_bgr: np.ndarray, res: VerificationResult | None, sim_frame: int | None = None,
                 display_fps: float | None = None, planner_cones: int | None = None,
                 show_rejected: bool = True) -> np.ndarray:
    """Draw YOLO boxes and LiDAR target labels onto a BGR image in place."""
    import cv2
    if res is not None:
        sx = img_bgr.shape[1] / res.image_size[0]
        sy = img_bgr.shape[0] / res.image_size[1]
        for i, d in enumerate(res.detections):
            matched = i not in res.camera_only
            col = GREEN if matched else ORANGE
            p1 = (int(d.x1 * sx), int(d.y1 * sy))
            p2 = (int(d.x2 * sx), int(d.y2 * sy))
            cv2.rectangle(img_bgr, p1, p2, col, 2)
            tag = f"cone {d.score:.2f}" + ("" if matched else " (no lidar)")
            cv2.putText(img_bgr, tag, (p1[0], max(12, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                        cv2.LINE_AA)
        for t in res.targets:
            if t.status == "unseen" or len(t.uv) == 0:
                continue
            if t.status == "not_cone" and not show_rejected:
                continue        # --no-red: hide the red "NOT CONE" LiDAR targets
            col = GREEN if t.status == "cone" else RED
            for u, v in t.uv[:: max(1, len(t.uv) // 60)]:
                cv2.circle(img_bgr, (int(u * sx), int(v * sy)), 2, col, -1)
            u1, v1, u2, v2 = t.uv_box
            if t.status == "cone":
                d = res.detections[t.det_index]
                cv2.putText(img_bgr, f"LIDAR {t.range_m:.1f} m = CONE", (int(d.x1 * sx), int(d.y2 * sy) + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1, cv2.LINE_AA)
            else:
                pad = 6
                cv2.rectangle(img_bgr, (int(u1 * sx) - pad, int(v1 * sy) - pad),
                              (int(u2 * sx) + pad, int(v2 * sy) + pad), RED, 1)
                cv2.putText(img_bgr, f"LIDAR {t.range_m:.1f} m NOT CONE", (int(u1 * sx) - pad, int(v2 * sy) + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED, 1, cv2.LINE_AA)
    # HUD
    lines = []
    if res is None:
        lines.append("waiting for first YOLO result...")
    else:
        c = res.counts()
        lag = "" if sim_frame is None else f" (lag {max(0, sim_frame - res.frame)} frames)"
        lines.append(f"verified frame {res.frame}{lag}   YOLO {res.yolo_ms:.0f} ms")
        lines.append(f"lidar targets {len(res.targets)}: {c['cone']} cone, {c['not_cone']} not cone, "
                     f"{c['unseen']} out of view   YOLO boxes {len(res.detections)}")
    if planner_cones is not None:
        lines.append(f"cones the planner drives on (YOLO-confirmed): {planner_cones}")
    if display_fps is not None:
        lines.append(f"display {display_fps:.0f} fps   [q] close window")
    y = 20
    for line in lines:
        cv2.putText(img_bgr, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img_bgr, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        y += 20
    return img_bgr


class LiveCameraWindow:
    """OpenCV window with the live front camera and the newest verification overlay.

    Runs in its own thread (window creation, drawing and event pumping all stay in
    that thread), so it keeps refreshing at ``max_fps`` independent of the sim loop.
    ``frame_source()`` returns ``(frame, rgb)`` or None.
    """

    def __init__(self, frame_source, verifier: AsyncConeVerifier, title: str = "Front camera - cone verification",
                 max_fps: float = 30.0, scale: float = 1.0, show_rejected: bool = True):
        self.frame_source, self.verifier = frame_source, verifier
        self.show_rejected = show_rejected
        self.title, self.period, self.scale = title, 1.0 / max(1.0, max_fps), scale
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> "LiveCameraWindow":
        import cv2  # noqa: F401  fail early, in the caller's thread, if OpenCV is missing
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera-window", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout_s: float = 2.0):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout_s)

    def _loop(self):
        import cv2
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        shown_frame, fps, t_last = None, 0.0, time.perf_counter()
        try:
            while self._running:
                t0 = time.perf_counter()
                item = self.frame_source()
                if item is not None and item[0] != shown_frame:
                    frame, rgb = item
                    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    if self.scale != 1.0:
                        img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
                    now = time.perf_counter()
                    fps = 0.9 * fps + 0.1 / max(1e-3, now - t_last) if fps else 1.0 / max(1e-3, now - t_last)
                    t_last = now
                    cm = self.verifier.cone_map
                    draw_overlay(img, self.verifier.latest(), frame, fps,
                                 None if cm is None else len(cm.confirmed()), self.show_rejected)
                    cv2.imshow(self.title, img)
                    shown_frame = frame
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                try:
                    if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1 and shown_frame is not None:
                        break       # closed with the X button
                except cv2.error:
                    break
                time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))
        finally:
            try:
                cv2.destroyWindow(self.title)
                cv2.waitKey(1)
            except Exception:
                pass
