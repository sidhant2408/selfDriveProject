"""Offline tests for the camera verification of LiDAR targets (no CARLA, no YOLO model)."""
import time

import numpy as np
import pytest

from cone_navigation.cone_verification import (AsyncConeVerifier, Detection, VerifyConfig,
                                               project_world_to_image, transform, verify_targets)

W, H, FOV = 1280, 720, 90.0


def translate(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


# Ego at the world origin facing +x; mounts as in lidar.py / camera.py
T_LIDAR = translate(0.0, 0.0, 2.0)
T_CAMERA = translate(1.5, 0.0, 1.6)


def ground(rng):
    x = rng.uniform(2, 40, 6000)
    y = rng.uniform(-6, 6, 6000)
    return np.column_stack([x, y, np.full_like(x, -2.0)])


def blob(rng, cx, cy, n=60, radius=0.15, height=0.7):
    a = rng.uniform(0, 2 * np.pi, n)
    r = rng.uniform(0, radius, n)
    z = -2.0 + rng.uniform(0.1, height, n)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a), z])


def scene():
    rng = np.random.default_rng(0)
    cone = blob(rng, 12.0, 1.5)              # a cone, seen by YOLO
    post = blob(rng, 15.0, -2.0)             # same size, but YOLO has no box on it
    side = blob(rng, 5.0, -5.5)              # outside the 90 deg camera view
    pts = np.vstack([ground(rng), cone, post, side])
    pts = np.column_stack([pts, np.ones(len(pts))]).astype(np.float32)   # x, y, z, intensity
    uv, _, ok = project_world_to_image(transform(T_LIDAR, cone), T_CAMERA, W, H, FOV)
    u1, v1 = uv[ok].min(axis=0)
    u2, v2 = uv[ok].max(axis=0)
    box = Detection(u1 - 3, v1 - 3, u2 + 3, v2 + 3, 0.9, "cone")
    far_box = Detection(100, 100, 140, 160, 0.6, "cone")                  # no LiDAR target in it
    return pts, [box, far_box]


def by_position(targets, x, y):
    return min(targets, key=lambda t: np.hypot(t.centroid_world[0] - x, t.centroid_world[1] - y))


def test_targets_labelled_against_yolo_boxes():
    pts, dets = scene()
    targets, camera_only = verify_targets(pts, T_LIDAR, T_CAMERA, W, H, FOV, dets, VerifyConfig())
    assert len(targets) == 3                 # ground removed, three blobs left
    assert by_position(targets, 12.0, 1.5).status == "cone"
    assert by_position(targets, 15.0, -2.0).status == "not_cone"
    assert by_position(targets, 5.0, -5.5).status == "unseen"
    assert camera_only == [1]


def test_ground_truth_evaluation_flags():
    pts, dets = scene()
    truth = np.array([[12.0, 1.5]])
    targets, _ = verify_targets(pts, T_LIDAR, T_CAMERA, W, H, FOV, dets, VerifyConfig(), truth)
    assert by_position(targets, 12.0, 1.5).near_true_cone is True
    assert by_position(targets, 15.0, -2.0).near_true_cone is False


def test_wide_objects_are_not_targets():
    rng = np.random.default_rng(1)
    x = rng.uniform(10, 16, 800)               # a 6 m long kerb-like strip
    kerb = np.column_stack([x, np.full_like(x, 3.0), np.full_like(x, -1.8)])
    pts = np.vstack([ground(rng), kerb])
    targets, _ = verify_targets(pts, T_LIDAR, T_CAMERA, W, H, FOV, [], VerifyConfig())
    assert targets == []


class SlowDetector:
    def __init__(self, delay_s):
        self.delay_s = delay_s
        self.calls = 0

    def detect(self, image_bgr):
        self.calls += 1
        time.sleep(self.delay_s)
        return []


def test_async_submit_never_blocks_and_keeps_newest():
    pts, _ = scene()
    rgb = np.zeros((H, W, 3), np.uint8)
    det = SlowDetector(0.1)
    v = AsyncConeVerifier(det, VerifyConfig(), log_every_s=1e9).start()
    try:
        t0 = time.perf_counter()
        for frame in range(20):
            v.submit(frame, rgb, T_CAMERA, pts, T_LIDAR)
            time.sleep(0.005)
        submit_time = time.perf_counter() - t0
        assert submit_time < 0.5                         # 20 submits, never waited for the 100 ms model
        deadline = time.perf_counter() + 3.0
        while (v.latest() is None or v.latest().frame != 19) and time.perf_counter() < deadline:
            time.sleep(0.02)
        assert v.latest().frame == 19                    # the newest pair is always processed
        assert det.calls < 20 and v.dropped > 0          # stale pairs were skipped
    finally:
        v.stop()


def test_overlay_draws():
    cv2 = pytest.importorskip("cv2")
    from cone_navigation.cone_verification import draw_overlay
    pts, dets = scene()

    class Fixed:
        def detect(self, img):
            return dets

    res = AsyncConeVerifier(Fixed(), VerifyConfig()).process_now(5, np.zeros((H, W, 3), np.uint8),
                                                                 T_CAMERA, pts, T_LIDAR)
    img = cv2.resize(np.zeros((H, W, 3), np.uint8), None, fx=0.75, fy=0.75)
    draw_overlay(img, res, sim_frame=7, display_fps=30.0)
    assert img.any()


def test_confirmed_targets_reach_the_planner_provider():
    from cone_navigation.verified_cones import VerifiedConeMap, VerifiedConeProvider
    pts, dets = scene()

    class Fixed:
        def detect(self, img):
            return dets

    cone_map = VerifiedConeMap()
    v = AsyncConeVerifier(Fixed(), VerifyConfig(), cone_map=cone_map, log_every_s=1e9)
    provider = VerifiedConeProvider(cone_map)
    rgb = np.zeros((H, W, 3), np.uint8)
    for frame in range(2):
        v.process_now(frame, rgb, T_CAMERA, pts, T_LIDAR)
    assert provider.get_cones() == []                 # not confident yet
    v.process_now(2, rgb, T_CAMERA, pts, T_LIDAR)
    cones = provider.get_cones()
    assert len(cones) == 1                            # the YOLO-confirmed target only, not the post
    c = cones[0]
    assert abs(c.x - 12.0) < 0.3 and abs(c.y - (-1.5)) < 0.3   # map frame = CARLA (x, -y)
    for frame in range(3, 8):                         # out of view / not seen again: stays (latched)
        v.process_now(frame, rgb, T_CAMERA, pts[:6000], T_LIDAR)
    assert len(provider.get_cones()) == 1


def test_low_confidence_boxes_do_not_create_cones():
    from cone_navigation.verified_cones import VerifiedConeMap
    pts, dets = scene()
    weak = [Detection(d.x1, d.y1, d.x2, d.y2, 0.2, d.label) for d in dets]

    class Fixed:
        def detect(self, img):
            return weak

    cone_map = VerifiedConeMap()
    v = AsyncConeVerifier(Fixed(), VerifyConfig(), cone_map=cone_map, log_every_s=1e9)
    for frame in range(5):
        v.process_now(frame, np.zeros((H, W, 3), np.uint8), T_CAMERA, pts, T_LIDAR)
    assert cone_map.confirmed() == []


def test_no_red_hides_rejected_targets():
    cv2 = pytest.importorskip("cv2")
    from cone_navigation.cone_verification import RED, draw_overlay
    pts, dets = scene()

    class Fixed:
        def detect(self, img):
            return dets

    res = AsyncConeVerifier(Fixed(), VerifyConfig()).process_now(5, np.zeros((H, W, 3), np.uint8),
                                                                 T_CAMERA, pts, T_LIDAR)
    def red_pixels(show):
        img = draw_overlay(np.zeros((H, W, 3), np.uint8), res, show_rejected=show)
        return int(np.all(img == np.array(RED, np.uint8), axis=2).sum())
    assert red_pixels(True) > 0
    assert red_pixels(False) == 0
