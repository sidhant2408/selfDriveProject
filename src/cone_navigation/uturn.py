"""U-turn (K-turn) maneuver for a fully closed road.

Pipeline
--------
1. STOPPING          wait until the car is stationary in front of the closure.
2. CHECKING_TURN_SPACE
                     Hybrid A* (rear-axle bicycle model, forward + reverse arcs)
                     searches for a collision-free path that ends in the
                     opposite-direction lane, facing the other way.  A wide U
                     does not fit in two lanes, so the search is free to use
                     reverse gear (3-point turn).
3. TURN_FORWARD / SHIFT_TO_* / TURN_REVERSE
                     The path is split into SEGMENTS at every gear change.
                     Each segment has a trapezoidal speed profile that ends at
                     exactly 0 m/s, so the car really stops at every cusp, the
                     gear is shifted while stationary, then the next segment
                     starts.  (A constant-speed reference can never stop at a
                     cusp - that is what froze the old controller.)
4. RETURNING_HOME    after the turn, blend into the opposite lane centre-line
                     and drive back towards the start area, stopping at the end.
5. COMPLETE

Every plan handed to the MPC is expressed for the ACTOR ORIGIN (as the MPC
expects); the search itself runs on the REAR AXLE, which is where the kinematic
bicycle model is exact.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np
from shapely.geometry import Polygon

from .planner import Plan
from .scenario import resolve_cones


class UTurnState(Enum):
    NORMAL_DRIVING = auto()
    CLOSURE_DETECTED = auto()
    STOPPING = auto()
    CHECKING_TURN_SPACE = auto()
    TURN_FORWARD = auto()
    SHIFT_TO_REVERSE = auto()
    TURN_REVERSE = auto()
    SHIFT_TO_FORWARD = auto()
    ALIGNING = auto()
    RETURNING_HOME = auto()
    COMPLETE = auto()
    ABORTED = auto()


@dataclass
class UTurnManeuver:
    plan: Plan
    reverse: bool = False
    completed: bool = False
    aborted: bool = False
    state: UTurnState = UTurnState.NORMAL_DRIVING
    reason: str = ""
    # Wheel angle (rad, left +) to pre-set while stationary at a cusp.  The runner
    # applies it instead of the MPC output so the wheels are already at the next
    # segment's initial lock when the car starts to move.
    steer_hint: float | None = None


@dataclass
class _Segment:
    """One constant-gear piece of the path (ACTOR-ORIGIN poses)."""
    pts: np.ndarray            # (n, 3)  x, y, yaw  (yaw = vehicle heading)
    gear: int                  # +1 forward, -1 reverse
    v_max: float               # speed cap for this segment (m/s, positive)
    kind: str                  # "turn" | "return"
    cum: np.ndarray = field(default=None)       # arc length at every point
    v_nofloor: np.ndarray = field(default=None)  # |v| profile without the floor
    d: np.ndarray = field(default=None)          # road-frame d of every point
    i_last: int = 0            # monotone progress index
    t_start: float | None = None
    still_since: float | None = None
    floor_boost: float = 0.0

    @property
    def length(self) -> float:
        return float(self.cum[-1])


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class UTurnController:
    """Hybrid-A* K-turn planner and executor.  Public API (unchanged):

        start(ego, road, scenario, geom=None)
        update(ego) -> UTurnManeuver
        abort(reason)
    """

    def __init__(self, config, geom=None, rear_axle_offset_m=None, max_steer_rad=None):
        self.config = config or {}
        self.geom = geom
        self._rear_off_arg = rear_axle_offset_m
        self._max_steer_arg = max_steer_rad

        self.state = UTurnState.NORMAL_DRIVING
        self.road = None
        self.scenario = None
        self.start_position = None
        self.start_yaw = None
        self.reason = ""

        # kept for the runner's debug print
        self.trajectory: list = []
        self.gears: list = []
        self.index = 0

        self.segments: list[_Segment] = []
        self.seg_idx = 0
        self.last_state = None
        self.plan_time_s = None
        self._replans = 0
        self.search_expansions = 0

        self._stop_t0 = None
        self._dwell_t0 = None
        self._d_goal = None
        self._cones = []
        self._cone_xy = np.zeros((0, 2))
        self._cone_r = 0.0

    # ------------------------------------------------------------------ config
    def _c(self, key, default):
        return type(default)(self.config.get(key, default)) if default is not None else self.config.get(key)

    @property
    def _rear_off(self):
        if self._rear_off_arg is not None:
            return float(self._rear_off_arg)
        return float(self.config.get("rear_axle_offset_m", 1.44))

    def _plan_steer(self):
        """Wheel angle the SEARCH may use.  Must be <= what the MPC/actuators can
        actually deliver, otherwise the planned path is tighter than the car can
        follow (the main reason the old path was untrackable)."""
        hw = float(self.geom.max_wheel_steer_rad)
        ctrl = float(self._max_steer_arg) if self._max_steer_arg is not None else 0.45
        margin = float(self.config.get("steer_margin", 0.92))
        return min(hw, ctrl) * margin

    # ------------------------------------------------------------------ public
    def start(self, ego, road, scenario, geom=None):
        if self.state != UTurnState.NORMAL_DRIVING:
            return
        if geom is not None:
            self.geom = geom
        if self.geom is None:
            self.abort("Vehicle geometry was not supplied.")
            return
        self.road = road
        self.scenario = scenario
        self.start_position = (ego.x, ego.y)
        self.start_yaw = ego.yaw
        self.last_state = ego
        self.state = UTurnState.CLOSURE_DETECTED
        self.reason = "Complete road closure detected."

    def abort(self, reason):
        self.state = UTurnState.ABORTED
        self.reason = str(reason)

    def update(self, ego):
        st = self.state
        t = float(ego.timestamp_s)
        self.last_state = ego

        if st == UTurnState.CLOSURE_DETECTED:
            self.state = UTurnState.STOPPING
            self._stop_t0 = None

        elif st == UTurnState.STOPPING:
            if abs(ego.speed_mps) < float(self.config.get("stop_speed_threshold_mps", 0.05)):
                self._stop_t0 = t if self._stop_t0 is None else self._stop_t0
                if t - self._stop_t0 >= float(self.config.get("stop_dwell_s", 0.5)):
                    self.state = UTurnState.CHECKING_TURN_SPACE
            else:
                self._stop_t0 = None

        elif st == UTurnState.CHECKING_TURN_SPACE:
            try:
                self._build_turn(ego)
            except Exception as exc:                      # noqa: BLE001
                self.abort(f"Trajectory generation failed: {exc}")

        elif st in (UTurnState.TURN_FORWARD, UTurnState.TURN_REVERSE,
                    UTurnState.RETURNING_HOME):
            try:
                self._drive(ego)
            except Exception as exc:                      # noqa: BLE001
                self.abort(f"Tracking failed: {exc}")

        elif st in (UTurnState.SHIFT_TO_REVERSE, UTurnState.SHIFT_TO_FORWARD,
                    UTurnState.ALIGNING):
            self._dwell(ego)

        # ---- build the result for the (possibly new) state
        if self.state == UTurnState.ABORTED:
            return self._hold(ego, aborted=True, reason=self.reason)
        if self.state == UTurnState.COMPLETE:
            return self._hold(ego, completed=True, reason="U-turn and return completed.")
        if self.state in (UTurnState.TURN_FORWARD, UTurnState.TURN_REVERSE,
                          UTurnState.RETURNING_HOME):
            return self._segment_result(ego)
        if self.state in (UTurnState.SHIFT_TO_REVERSE, UTurnState.SHIFT_TO_FORWARD,
                          UTurnState.ALIGNING):
            nxt = self.segments[self.seg_idx + 1]
            return self._hold(ego, reverse=nxt.gear < 0,
                              reason="Stopped - shifting gear and pre-steering.",
                              steer_hint=self._initial_steer(nxt))
        return self._hold(ego, reason=self.reason or "Holding position.")

    # =====================================================================
    # Geometry helpers
    # =====================================================================
    def _allowed_band(self):
        """Lateral band [d_lo, d_hi] the car may occupy: ego lane, everything
        between it and the nearest opposite-direction lane, and that lane."""
        lanes = sorted(self.road.lanes, key=lambda l: l.d_center)
        ego_lane = min(lanes, key=lambda l: abs(l.d_center))
        opp = [l for l in lanes if not l.same_direction]
        if not opp:
            raise RuntimeError("No opposite-direction lane is mapped.")
        opp_lane = min(opp, key=lambda l: abs(l.d_center - ego_lane.d_center))
        return (min(ego_lane.d_min, opp_lane.d_min),
                max(ego_lane.d_max, opp_lane.d_max),
                float(opp_lane.d_center))

    def _prepare_collision(self):
        clearance = float(self.config.get("vehicle_clearance_m", 0.15))
        g = self.geom
        self._hl = g.length_m / 2.0 + clearance
        self._hw = g.width_m / 2.0 + clearance
        self._bbox_from_rear = self._rear_off + float(g.bbox_center_offset_x_m)
        self._veh_radius = math.hypot(self._hl, self._hw)
        # never plan closer than `closure_standoff_m` to the nearest cone ahead
        standoff = float(self.config.get("closure_standoff_m", 4.0))
        s_cones = []
        for c in resolve_cones(self.scenario, self.road):
            s_c, _ = self.road.reference.to_frenet(c.x, c.y)
            s_cones.append(s_c)
        self._s_hi = min([float(self.road.reference.length)] + [sc - standoff for sc in s_cones])
        cones = resolve_cones(self.scenario, self.road)
        self._cones = [Polygon(c.footprint(margin_m=clearance)) for c in cones]
        self._cone_xy = np.array([[c.x, c.y] for c in cones]) if cones else np.zeros((0, 2))
        self._cone_r = max((math.hypot(c.length, c.width) / 2.0 + clearance for c in cones), default=0.0)

    def _make_local_reference(self, ego):
        """Windowed copy of the reference line (cheaper to_frenet in the search)."""
        from .frames import ReferenceLine
        ref = self.road.reference
        s0, _ = ref.to_frenet(ego.x, ego.y)
        win = float(self.config.get("search_window_m", 20.0))
        keep = np.nonzero((ref.s >= s0 - win) & (ref.s <= s0 + win))[0]
        if len(keep) < 2:
            keep = np.arange(len(ref.s))
        i0, i1 = max(0, keep[0] - 1), min(len(ref.s) - 1, keep[-1] + 1)
        self._ref_local = ReferenceLine(ref.xy[i0:i1 + 1])
        self._s_off = float(ref.s[i0])

    def _poses_safe(self, xr, yr, yaw):
        """Vectorised over poses: rear-axle poses -> (safe[n] bool, s_rear, d_rear)."""
        ref = self._ref_local
        c, s = np.cos(yaw), np.sin(yaw)
        cx = xr + self._bbox_from_rear * c
        cy = yr + self._bbox_from_rear * s
        hl, hw = self._hl, self._hw
        px = np.stack([cx + hl * c - hw * s, cx + hl * c + hw * s,
                       cx - hl * c + hw * s, cx - hl * c - hw * s], axis=1)
        py = np.stack([cy + hl * s + hw * c, cy + hl * s - hw * c,
                       cy - hl * s - hw * c, cy - hl * s + hw * c], axis=1)
        n = len(xr)
        S, D = ref.to_frenet(np.concatenate([px.ravel(), xr]), np.concatenate([py.ravel(), yr]))
        Sc = S[:4 * n].reshape(n, 4) + self._s_off
        Dc = D[:4 * n].reshape(n, 4)
        safe = (np.all(Dc >= self._d_lo, axis=1) & np.all(Dc <= self._d_hi, axis=1)
                & np.all(Sc >= 0.0, axis=1) & np.all(Sc <= self._s_hi, axis=1))
        # cones: circle pre-filter for all poses at once, exact polygon test only if close
        if len(self._cone_xy) and safe.any():
            reach = self._veh_radius + self._cone_r
            dist = np.hypot(cx[:, None] - self._cone_xy[None, :, 0],
                            cy[:, None] - self._cone_xy[None, :, 1])
            for i, j in zip(*np.nonzero((dist < reach) & safe[:, None])):
                if Polygon(np.column_stack([px[i], py[i]])).intersects(self._cones[j]):
                    safe[i] = False
        return safe, S[4 * n:] + self._s_off, D[4 * n:]

    # =====================================================================
    # Hybrid A*
    # =====================================================================
    def _search(self, ego, root_gear=1):
        cfg = self.config
        ref = self.road.reference
        L = float(self.geom.wheelbase_m)
        delta_max = self._plan_steer()
        if L <= 0 or delta_max <= 0:
            raise RuntimeError("Invalid wheelbase or steering limit.")

        off = self._rear_off
        x0 = ego.x - off * math.cos(ego.yaw)
        y0 = ego.y - off * math.sin(ego.yaw)

        prim = float(cfg.get("primitive_length_m", 1.0))
        sub = float(cfg.get("trajectory_sample_spacing_m", 0.25))
        n_sub = max(1, int(round(prim / sub)))
        sub = prim / n_sub
        res_xy = float(cfg.get("search_xy_resolution_m", 0.4))
        n_yaw = int(cfg.get("search_yaw_bins", 36))
        yaw_res = 2.0 * math.pi / n_yaw
        max_nodes = int(cfg.get("max_search_nodes", 60000))
        max_time = float(cfg.get("max_plan_time_s", 40.0))
        radius = float(cfg.get("max_candidate_radius_m", 14.0))

        w_rev = float(cfg.get("reverse_penalty", 0.6))
        w_switch = float(cfg.get("gear_switch_penalty", 15.0))
        w_steer = float(cfg.get("steer_penalty", 0.15))
        w_dsteer = float(cfg.get("steer_change_penalty", 0.4))
        h_w = float(cfg.get("heuristic_weight", 1.0))
        h_yaw = float(cfg.get("heuristic_yaw_weight", 4.0))
        tol_d = float(cfg.get("goal_lateral_tol_m", 0.9))
        tol_yaw = math.radians(float(cfg.get("goal_heading_tol_deg", 12.0)))

        d_goal = self._d_goal

        # pre-computed local primitives: for each (steer, gear) the poses after
        # each sub-step in the frame of the start pose (exact circular arcs)
        steer_set = delta_max * np.array(cfg.get("steer_fractions", [-1.0, -0.5, 0.0, 0.5, 1.0]), dtype=float)
        prims = []
        for si, delta in enumerate(steer_set):
            kappa = math.tan(delta) / L
            for gear in (1, -1):
                sd = gear * sub * np.arange(1, n_sub + 1)
                if abs(kappa) < 1e-9:
                    lx, ly, lyaw = sd, np.zeros_like(sd), np.zeros_like(sd)
                else:
                    lx = np.sin(kappa * sd) / kappa
                    ly = (1.0 - np.cos(kappa * sd)) / kappa
                    lyaw = kappa * sd
                prims.append((si, gear, lx, ly, lyaw))

        PLX = np.array([p[2] for p in prims]); PLY = np.array([p[3] for p in prims])
        PLYAW = np.array([p[4] for p in prims]); PMETA = [(p[0], p[1]) for p in prims]

        def key(x, y, yaw, gear):
            return (int(math.floor(x / res_xy)), int(math.floor(y / res_xy)),
                    int((yaw % (2 * math.pi)) / yaw_res) % n_yaw, gear)

        # node = [x, y, yaw, gear, g, parent, steer_idx, samples(ndarray n,3)]
        nodes = [[x0, y0, ego.yaw, root_gear, 0.0, -1, len(steer_set) // 2, None]]
        lref = self._ref_local
        s0, d0 = lref.to_frenet(x0, y0)

        def heuristic(d, yaw, s):
            e_yaw = abs(_wrap(yaw - (float(lref.heading_at(s - self._s_off)) + math.pi)))
            return h_w * (abs(d - d_goal) + h_yaw * e_yaw)

        openq = [(heuristic(d0, ego.yaw, s0 + self._s_off), 0, 0)]
        best = {key(x0, y0, ego.yaw, root_gear): 0.0}
        counter = 0
        expanded = 0
        t_begin = time.perf_counter()
        goal_id = None

        while openq and expanded < max_nodes:
            _, _, nid = heapq.heappop(openq)
            x, y, yaw, gear, g, parent, steer_i, _ = nodes[nid]
            k = key(x, y, yaw, gear)
            if g > best.get(k, math.inf) + 1e-9:
                continue
            expanded += 1

            if nid != 0:
                s_c, d_c = lref.to_frenet(x, y)
                e_yaw = abs(_wrap(yaw - (float(lref.heading_at(s_c)) + math.pi)))
                if abs(d_c - d_goal) <= tol_d and e_yaw <= tol_yaw and gear > 0:
                    goal_id = nid
                    break

            if expanded % 200 == 0 and time.perf_counter() - t_begin > max_time:
                break
            if math.hypot(x - x0, y - y0) > radius:
                continue

            cy_, sy_ = math.cos(yaw), math.sin(yaw)
            WX = x + cy_ * PLX - sy_ * PLY                    # (n_prim, n_sub)
            WY = y + sy_ * PLX + cy_ * PLY
            WYAW = yaw + PLYAW
            safe, S_all, D_all = self._poses_safe(WX.ravel(), WY.ravel(), WYAW.ravel())
            safe = safe.reshape(WX.shape).all(axis=1)
            S_all = S_all.reshape(WX.shape)
            D_all = D_all.reshape(WX.shape)
            for pi, (si, ngear) in enumerate(PMETA):
                if not safe[pi]:
                    continue
                cost = g + prim * (1.0 + (w_rev if ngear < 0 else 0.0))
                cost += w_steer * abs(steer_set[si]) / delta_max * prim
                if ngear != gear:
                    cost += w_switch
                if nid != 0:
                    cost += w_dsteer * abs(si - steer_i) / max(1, len(steer_set) - 1)
                nx, ny, nyaw = float(WX[pi, -1]), float(WY[pi, -1]), float(_wrap(WYAW[pi, -1]))
                nk = key(nx, ny, nyaw, ngear)
                if cost >= best.get(nk, math.inf) - 1e-9:
                    continue
                best[nk] = cost
                counter += 1
                nodes.append([nx, ny, nyaw, ngear, cost, nid, si,
                              np.column_stack([WX[pi], WY[pi], WYAW[pi]])])
                heapq.heappush(openq, (cost + heuristic(float(D_all[pi, -1]), nyaw, float(S_all[pi, -1])),
                                       counter, len(nodes) - 1))

        self.search_expansions = expanded
        self.plan_time_s = time.perf_counter() - t_begin
        if goal_id is None:
            raise RuntimeError(
                "No feasible U-turn found inside the mapped lanes "
                f"({expanded} nodes, {self.plan_time_s:.1f} s). Vehicle will remain stopped.")

        # ---- reconstruct (rear-axle poses with gear)
        chain = []
        nid = goal_id
        while nid > 0:
            chain.append(nid)
            nid = nodes[nid][5]
        chain.reverse()
        pts = [(x0, y0, ego.yaw, root_gear or 1)]
        for nid in chain:
            samples, gear = nodes[nid][7], nodes[nid][3]
            for row in samples:
                pts.append((float(row[0]), float(row[1]), float(row[2]), gear))
        return pts

    # =====================================================================
    # Build the turn
    # =====================================================================
    def _build_turn(self, ego):
        self._d_lo, self._d_hi, self._d_goal = self._allowed_band()
        self._road_len = float(self.road.reference.length)
        self._prepare_collision()
        self._replans = 0
        segs = self._plan_turn(ego, root_gear=1)
        self.segments = segs
        self.seg_idx = 0
        self._enter_segment(0, ego)
        n_rev = sum(1 for sg in segs if sg.gear < 0)
        self.reason = (f"Turn path: {len(segs)} segments ({n_rev} reverse), "
                       f"{self.search_expansions} nodes in {self.plan_time_s:.1f} s.")

    def _in_goal(self, ego):
        """Is the car already in the opposite lane, facing back down the road?"""
        ref = self.road.reference
        off = self._rear_off
        xr, yr = ego.x - off * math.cos(ego.yaw), ego.y - off * math.sin(ego.yaw)
        s, d = ref.to_frenet(xr, yr)
        e_yaw = abs(_wrap(ego.yaw - (float(ref.heading_at(s)) + math.pi)))
        return (abs(d - self._d_goal) <= float(self.config.get("goal_lateral_tol_m", 0.9))
                and e_yaw <= math.radians(float(self.config.get("goal_heading_tol_deg", 12.0))))

    def _plan_turn(self, ego, root_gear):
        """Hybrid A* from the CURRENT pose -> list of constant-gear segments."""
        self._make_local_reference(ego)
        rear_path = self._search(ego, root_gear=root_gear)

        # rear axle -> actor origin, split into constant-gear segments
        off = self._rear_off
        origin = [(x + off * math.cos(yaw), y + off * math.sin(yaw), yaw, gear)
                  for x, y, yaw, gear in rear_path]
        origin[0] = (ego.x, ego.y, ego.yaw, origin[1][3])      # exact start pose

        raw = []
        cur = [origin[0][:3]]
        cur_gear = origin[1][3]
        for p in origin[1:]:
            if p[3] != cur_gear:
                raw.append((cur_gear, cur))
                cur = [cur[-1]]                                   # cusp pose is shared
                cur_gear = p[3]
            cur.append(p[:3])
        raw.append((cur_gear, cur))

        v_fwd = float(self.config.get("max_forward_turn_speed_mps", 1.5))
        v_rev = float(self.config.get("max_reverse_speed_mps", 1.0))
        self.trajectory = [(*q[:3], g) for g, pts in raw for q in pts]
        self.gears = [g for g, pts in raw for _ in pts]
        return [self._make_segment(np.array(pts), gear, v_rev if gear < 0 else v_fwd, "turn")
                for gear, pts in raw]

    # =====================================================================
    # Segments
    # =====================================================================
    def _make_segment(self, pts, gear, v_max, kind):
        # resample at uniform spacing so the MPC reference is well-behaved
        spacing = float(self.config.get("trajectory_sample_spacing_m", 0.25))
        d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        cum0 = np.concatenate([[0.0], np.cumsum(d)])
        total = cum0[-1]
        if total < 1e-6:
            raise RuntimeError("Degenerate path segment.")
        n = max(2, int(math.ceil(total / spacing)) + 1)
        cum = np.linspace(0.0, total, n)
        x = np.interp(cum, cum0, pts[:, 0])
        y = np.interp(cum, cum0, pts[:, 1])
        yaw = np.interp(cum, cum0, np.unwrap(pts[:, 2]))
        a_acc = float(self.config.get("accel_mps2", 0.6))
        a_dec = float(self.config.get("decel_mps2", 0.5))
        floor = float(self.config.get("min_creep_speed_mps", 0.3))
        v = np.minimum(np.sqrt(floor ** 2 + 2.0 * a_acc * cum),
                       np.sqrt(2.0 * a_dec * np.maximum(total - cum, 0.0)))
        v = np.minimum(v, v_max)
        _, dd = self.road.reference.to_frenet(x, y)
        return _Segment(pts=np.column_stack([x, y, yaw]), gear=gear, v_max=v_max, kind=kind,
                        cum=cum, v_nofloor=v, d=dd)

    def _enter_segment(self, idx, ego):
        self.seg_idx = idx
        seg = self.segments[idx]
        seg.t_start = float(ego.timestamp_s)
        seg.i_last = 0
        seg.still_since = None
        seg.floor_boost = 0.0
        self.index = idx
        if seg.kind == "return":
            self.state = UTurnState.RETURNING_HOME
        else:
            self.state = UTurnState.TURN_REVERSE if seg.gear < 0 else UTurnState.TURN_FORWARD

    def _project(self, seg, ego):
        """Progress (m along segment) and lateral distance of the ego origin."""
        i0 = max(0, seg.i_last - 2)
        i1 = min(len(seg.cum) - 1, seg.i_last + 60)
        P = seg.pts[i0:i1 + 1, :2]
        if len(P) < 2:
            return seg.length, 0.0
        a, b = P[:-1], P[1:]
        ab = b - a
        L2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
        t = np.clip(np.einsum("ij,ij->i", np.array([ego.x, ego.y]) - a, ab) / L2, 0.0, 1.0)
        proj = a + t[:, None] * ab
        dist = np.hypot(proj[:, 0] - ego.x, proj[:, 1] - ego.y)
        k = int(np.argmin(dist))
        seg.i_last = max(seg.i_last, i0 + k)
        p = seg.cum[i0 + k] + t[k] * (seg.cum[i0 + k + 1] - seg.cum[i0 + k])
        return float(p), float(dist[k])

    def _drive(self, ego):
        seg = self.segments[self.seg_idx]
        t = float(ego.timestamp_s)
        p, lateral = self._project(seg, ego)
        remaining = seg.length - p
        speed = abs(ego.speed_mps)
        tol = float(self.config.get("waypoint_tolerance_m", 0.20))
        v_stop = float(self.config.get("stop_speed_threshold_mps", 0.05))

        if lateral > float(self.config.get("max_tracking_error_m", 2.0)):
            self.abort(f"Lost the path (off by {lateral:.2f} m).")
            return

        # arrived: close to the end AND stopped
        if remaining <= max(tol, 0.30) and speed < max(v_stop, 0.08):
            self._finish_segment(ego)
            return

        # stall handling: raise the creep speed if the car refuses to move
        if t - (seg.t_start or t) > 1.0 and speed < 0.03 and remaining > tol:
            seg.still_since = t if seg.still_since is None else seg.still_since
            stalled = t - seg.still_since
            seg.floor_boost = min(0.45, 0.15 * math.floor(stalled / 1.5))
            if stalled > float(self.config.get("stall_abort_s", 10.0)):
                self.abort("Vehicle is not moving along the planned path.")
        elif speed > 0.1:
            seg.still_since = None
            seg.floor_boost = 0.0

    def _finish_segment(self, ego):
        seg = self.segments[self.seg_idx]
        if seg.kind == "turn":
            # The car never stops exactly on the planned cusp pose.  Re-plan the
            # rest of the turn from where it really is, instead of replaying a
            # path that starts a few centimetres / degrees away from the car.
            keep = self.segments[:self.seg_idx + 1]
            if self._in_goal(ego):
                self.segments = keep
            else:
                if self._replans >= int(self.config.get("max_replans", 6)):
                    self.abort("Too many direction changes; giving up the turn.")
                    return
                self._replans += 1
                old_rest = self.segments[self.seg_idx + 1:]
                try:
                    new = self._plan_turn(ego, root_gear=0)
                except Exception as exc:                          # noqa: BLE001
                    self.abort(f"Re-planning failed: {exc}")
                    return
                # Keep the original remainder if the re-plan is needlessly longer
                # (extra shuffles) and the car is close to where the plan expected it.
                if old_rest and len(new) > len(old_rest):
                    x0, y0, yaw0 = seg.pts[-1]
                    print(f"[UTURN] cusp offset {math.hypot(ego.x-x0, ego.y-y0):.2f} m, {math.degrees(_wrap(ego.yaw-yaw0)):+.1f} deg; replan {len(new)} vs old {len(old_rest)}")
                    near = (math.hypot(ego.x - x0, ego.y - y0) < float(self.config.get("replan_keep_dist_m", 0.35))
                            and abs(_wrap(ego.yaw - yaw0)) < math.radians(float(self.config.get("replan_keep_yaw_deg", 10.0))))
                    if near:
                        new = old_rest
                self.segments = keep + new
            if (self.seg_idx + 1 >= len(self.segments)
                    and bool(self.config.get("return_to_start", True))):
                self._append_return(ego)                          # may complete or abort
                if self.state in (UTurnState.COMPLETE, UTurnState.ABORTED):
                    return
        if self.seg_idx + 1 < len(self.segments):
            nxt = self.segments[self.seg_idx + 1]
            if nxt.gear != seg.gear:
                self.state = (UTurnState.SHIFT_TO_REVERSE if nxt.gear < 0
                              else UTurnState.SHIFT_TO_FORWARD)
            else:
                self.state = UTurnState.ALIGNING                  # same gear: just pre-steer
            self._dwell_t0 = float(ego.timestamp_s)
            return
        self.state = UTurnState.COMPLETE

    def _initial_steer(self, seg):
        """Wheel angle (map frame, left +) the bicycle model needs to start `seg`."""
        L = float(self.geom.wheelbase_m)
        k = int(np.searchsorted(seg.cum, 1.5))
        k = min(max(k, 1), len(seg.cum) - 1)
        dyaw = float(np.unwrap(seg.pts[:k + 1, 2])[-1] - seg.pts[0, 2])
        kappa = dyaw / max(float(seg.cum[k]), 1e-6)          # d(yaw)/d(distance travelled)
        delta = math.atan(seg.gear * L * kappa)              # reverse flips the sign
        return float(np.clip(delta, -self._plan_steer(), self._plan_steer()))

    def _dwell(self, ego):
        t = float(ego.timestamp_s)
        if (t - self._dwell_t0 >= float(self.config.get("shift_dwell_s", 2.0))
                and abs(ego.speed_mps) < 0.08):
            self._enter_segment(self.seg_idx + 1, ego)

    # =====================================================================
    # Return leg (opposite lane, back towards the start area)
    # =====================================================================
    def _append_return(self, ego):
        ref = self.road.reference
        goal = getattr(self.scenario, "goal", None)
        if goal is not None:
            s_target = 0.5 * (float(goal.s_min) + float(goal.s_max))
        else:
            s_target, _ = ref.to_frenet(*self.start_position)
        # the car drives head-first towards s=0: keep its nose inside the mapped road
        nose = float(self.geom.bbox_center_offset_x_m) + self._hl + 0.5
        s_target = max(s_target, nose)
        s_c, d_c = ref.to_frenet(ego.x, ego.y)
        if s_c - s_target < 1.0:                       # already home
            self.state = UTurnState.COMPLETE
            return

        total = s_c - s_target
        blend = min(float(self.config.get("return_blend_length_m", 8.0)), total)
        step = float(self.config.get("trajectory_sample_spacing_m", 0.25))
        ss = np.arange(s_c, s_target - 1e-9, -step)
        u = np.clip((s_c - ss) / max(blend, 1e-6), 0.0, 1.0)
        dd = d_c + (self._d_goal - d_c) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
        x, y, _ = ref.to_world(ss, dd)
        yaw = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
        yaw[0] = ego.yaw if abs(_wrap(ego.yaw - yaw[0])) < math.radians(30) else yaw[0]

        # every sample must still be collision-free / inside the lanes
        off = self._rear_off
        ok, _, _ = self._poses_safe(x - off * np.cos(yaw), y - off * np.sin(yaw), yaw)
        if not bool(np.all(ok)):
            self.abort("Return path is blocked or leaves the permitted lanes.")
            return

        v_ret = float(self.config.get("return_speed_mps", 2.5))
        seg = self._make_segment(np.column_stack([x, y, yaw]), 1, v_ret, "return")
        self.segments.append(seg)

    # =====================================================================
    # Results handed to the runner / MPC
    # =====================================================================
    def _segment_result(self, ego):
        seg = self.segments[self.seg_idx]
        i = max(0, seg.i_last - 1)
        j = min(len(seg.cum), i + int(self.config.get("mpc_window_points", 80)))
        if j - i < 2:
            i, j = len(seg.cum) - 2, len(seg.cum)
        x, y, yaw = seg.pts[i:j, 0], seg.pts[i:j, 1], seg.pts[i:j, 2]

        floor = float(self.config.get("min_creep_speed_mps", 0.3)) + seg.floor_boost
        v = np.maximum(seg.v_nofloor[i:j], floor)
        v = np.minimum(v, seg.v_max)
        if j == len(seg.cum):
            v[-1] = 0.0                                # the segment ends at rest
        v = seg.gear * v

        s = seg.cum[i:j] - seg.cum[i]
        kappa = np.zeros(len(x))
        if len(x) > 2:
            kappa[1:] = np.diff(np.unwrap(yaw)) / np.maximum(np.diff(s), 1e-4)

        plan = Plan(decision="PASS", reason=f"U-turn {seg.kind} segment {self.seg_idx + 1}/{len(self.segments)}",
                    s=s, d=seg.d[i:j], x=x, y=y, yaw=yaw, v=v, kappa=kappa,
                    d_target=float(seg.d[j - 1]))
        return UTurnManeuver(plan=plan, reverse=seg.gear < 0, state=self.state,
                             reason=f"{seg.kind} segment {self.seg_idx + 1}/{len(self.segments)}, "
                                    f"{'reverse' if seg.gear < 0 else 'forward'}, {seg.length:.1f} m")

    def _hold(self, ego, completed=False, aborted=False, reverse=False, reason="",
              steer_hint=None):
        """Stand-still plan.  The position reference is the point where the car
        will come to rest if it brakes now (not its current position): pinning the
        reference to the current position makes the MPC pull a still-rolling car
        BACKWARDS, which shows up as a small reverse creep after the first stop."""
        v = float(ego.speed_mps)
        decel = float(self.config.get("hold_decel_mps2", 1.5))
        stop_dist = v * abs(v) / (2.0 * decel)               # signed along heading
        hx = ego.x + stop_dist * math.cos(ego.yaw)
        hy = ego.y + stop_dist * math.sin(ego.yaw)
        plan = Plan(decision="STOP", reason="U-turn controller holding position",
                    s=np.zeros(2), d=np.zeros(2),
                    x=np.array([hx, hx], dtype=float),
                    y=np.array([hy, hy], dtype=float),
                    yaw=np.array([ego.yaw, ego.yaw], dtype=float),
                    v=np.zeros(2), kappa=np.zeros(2), d_target=0.0)
        return UTurnManeuver(plan=plan, reverse=reverse, completed=completed,
                             aborted=aborted, state=self.state, reason=reason,
                             steer_hint=steer_hint)