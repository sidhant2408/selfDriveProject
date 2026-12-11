
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import heapq
import math

import numpy as np
from shapely.geometry import Polygon, box

from .planner import Plan
from .state import EgoState, ego_footprint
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


class UTurnController:
    """
    Hybrid A* U-turn planner.

    Searches using forward/reverse bicycle-model primitives.
    Every sampled vehicle footprint must remain inside mapped lanes
    and must not intersect a cone.
    """

    def __init__(self, config, geom=None):
        self.config = config
        self.geom = geom
        self.state = UTurnState.NORMAL_DRIVING

        self.road = None
        self.scenario = None
        self.start_position = None
        self.start_yaw = None

        self.trajectory = []
        self.gears = []
        self.index = 0
        self.reason = ""

        self.last_state = None
        self.return_path = None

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

    def update(self, ego):
        # print(
        #     f"[UTURN] state={maneuver.state} "
        #     f"index={uturn_controller.index}/"
        #     f"{len(uturn_controller.trajectory)} "
        #     f"reverse={maneuver.reverse} "
        #     f"completed={maneuver.completed} "
        #     f"aborted={maneuver.aborted} "
        #     f"reason={maneuver.reason} "
        #     f"speed={ego.speed_mps:.2f}"
        # )
        if self.index in (28, 29, 30, 31, 32, 33):
            print("[UTURN PATH DEBUG]")
            for j in range(max(0, self.index - 2),
                        min(len(self.trajectory), self.index + 4)):
                x, y, yaw, v = self.trajectory[j]
                print(
                    f"path[{j}]: "
                    f"x={x:.3f}, y={y:.3f}, "
                    f"yaw={yaw:.3f}, v={v:.3f}, "
                    f"gear={self.gears[j]}"
                )


        if self.state == UTurnState.CLOSURE_DETECTED:
            self.state = UTurnState.STOPPING

        elif self.state == UTurnState.STOPPING:
            if abs(ego.speed_mps) < float(
                self.config.get("stop_speed_threshold_mps", 0.05)
            ):
                self.state = UTurnState.CHECKING_TURN_SPACE

        elif self.state == UTurnState.CHECKING_TURN_SPACE:
            try:
                self._build_trajectory(ego)
            except Exception as exc:
                self.abort(f"Trajectory generation failed: {exc}")

        elif self.state in (
            UTurnState.TURN_FORWARD,
            UTurnState.TURN_REVERSE,
            UTurnState.SHIFT_TO_REVERSE,
            UTurnState.SHIFT_TO_FORWARD,
            UTurnState.ALIGNING,
            UTurnState.RETURNING_HOME,
        ):
            self._advance(ego)

        if self.state == UTurnState.ABORTED:
            return self._result(
                ego, aborted=True, reason=self.reason
            )

        if self.state == UTurnState.COMPLETE:
            return self._result(
                ego, completed=True, reason="U-turn and return completed."
            )

        if not self.trajectory:
            return self._result(
                ego, reason=self.reason or "Holding position."
            )

        return self._trajectory_result()

    def abort(self, reason):
        self.state = UTurnState.ABORTED
        self.reason = str(reason)

    # ---------------------------------------------------------
    # Road and collision geometry
    # ---------------------------------------------------------

    def _allowed_lanes(self):
        # Include ego lane, intervening same-direction lane,
        # and opposite-direction lane. Exclude every other lane.
        lanes = sorted(self.road.lanes, key=lambda lane: lane.d_center)

        ego_lane = min(
            lanes,
            key=lambda lane: abs(lane.d_center)
        )

        opposite = [
            lane for lane in lanes
            if not lane.same_direction
        ]

        if not opposite:
            raise RuntimeError("No opposite-direction lane is mapped.")

        opposite_lane = min(
            opposite,
            key=lambda lane: abs(lane.d_center)
        )

        lo = min(ego_lane.d_min, opposite_lane.d_min)
        hi = max(ego_lane.d_max, opposite_lane.d_max)

        # Include intervening lanes only between the two selected lanes.
        return lo, hi

    def _is_safe(self, x, y, yaw, cones):
        cfg = self.config
        clearance = float(cfg.get("vehicle_clearance_m", 0.15))

        state = EgoState(
            x=float(x),
            y=float(y),
            yaw=float(yaw),
            speed_mps=0.0,
            timestamp_s=0.0,
        )

        footprint = Polygon(
            ego_footprint(state, self.geom, buffer_m=clearance)
        )

        if not footprint.is_valid:
            return False

        # Check every vehicle corner against the permitted lane union.
        d_min, d_max = self._allowed_lanes()

        for px, py in np.asarray(footprint.exterior.coords)[:-1]:
            s, d = self.road.reference.to_frenet(float(px), float(py))

            if d < d_min or d > d_max:
                return False

            if s < 0.0 or s > self.road.reference.length:
                return False

        # Check collision with every cone footprint.
        for cone in cones:
            obstacle = Polygon(
                cone.footprint(margin_m=clearance)
            )
            if footprint.intersects(obstacle):
                return False

        return True

    # ---------------------------------------------------------
    # Hybrid A* search
    # ---------------------------------------------------------

    def _build_trajectory(self, ego):
        cfg = self.config
        cones = resolve_cones(self.scenario, self.road)

        step = float(cfg.get("trajectory_step_m", 0.5))
        max_nodes = int(cfg.get("max_search_nodes", 50000))
        max_distance = float(cfg.get("max_candidate_radius_m", 12.0))

        wheelbase = self.geom.wheelbase_m
        max_steer = self.geom.max_wheel_steer_rad

        if wheelbase <= 0 or max_steer <= 0:
            raise RuntimeError("Invalid wheelbase or steering limit.")

        start = (
            float(ego.x),
            float(ego.y),
            float(ego.yaw),
            1,
        )

        s0, d0 = self.road.reference.to_frenet(ego.x, ego.y)

        # Target pose: approximately the same longitudinal position,
        # in the opposite lane, facing 180 degrees from the start.
        opposite_lanes = [
            lane for lane in self.road.lanes
            if not lane.same_direction
        ]

        if not opposite_lanes:
            raise RuntimeError("No opposite-direction lane available.")

        target_lane = min(
            opposite_lanes,
            key=lambda lane: abs(lane.d_center - d0)
        )

        goal_x, goal_y, goal_yaw = self.road.reference.to_world(
            s0, target_lane.d_center
        )

        goal_yaw = self._wrap(ego.yaw + math.pi)

        # State discretization.
        xy_resolution = 0.5
        yaw_bins = 24

        def key(state):
            x, y, yaw, gear = state
            return (
                round(x / xy_resolution),
                round(y / xy_resolution),
                round((self._wrap(yaw) + math.pi)
                      / (2 * math.pi) * yaw_bins) % yaw_bins,
                gear,
            )

        def heuristic(state):
            x, y, yaw, _ = state
            distance = math.hypot(goal_x - x, goal_y - y)
            heading_error = abs(self._wrap(goal_yaw - yaw))
            return distance + 2.0 * heading_error

        queue = []
        counter = 0

        heapq.heappush(
            queue,
            (heuristic(start), 0.0, counter, start, None, None)
        )

        best = {key(start): 0.0}
        parents = {}
        states = {key(start): start}

        steering_values = (-max_steer, 0.0, max_steer)
        gears = (1, -1)

        goal_key = None
        expanded = 0

        while queue and expanded < max_nodes:
            _, cost, _, current, parent_key, control = heapq.heappop(queue)

            current_key = key(current)

            if cost > best.get(current_key, float("inf")):
                continue

            if parent_key is not None:
                parents[current_key] = (parent_key, control)

            states[current_key] = current
            expanded += 1

            x, y, yaw, gear = current

            position_error = math.hypot(
                goal_x - x, goal_y - y
            )
            heading_error = abs(
                self._wrap(goal_yaw - yaw)
            )

            if position_error < 1.0 and heading_error < math.radians(15):
                goal_key = current_key
                break

            if math.hypot(x - ego.x, y - ego.y) > max_distance:
                continue

            for next_gear in gears:
                for steer in steering_values:
                    # Gear changes are only allowed at a stopped node.
                    # The search models them as a stationary transition.
                    if next_gear != gear:
                        nxt = (x, y, yaw, next_gear)
                        next_cost = cost + 2.0

                        nk = key(nxt)
                        if next_cost < best.get(nk, float("inf")):
                            best[nk] = next_cost
                            counter += 1
                            heapq.heappush(
                                queue,
                                (
                                    next_cost + heuristic(nxt),
                                    next_cost,
                                    counter,
                                    nxt,
                                    current_key,
                                    (0.0, next_gear),
                                ),
                            )
                        continue

                    # Integrate the bicycle model.
                    ds = step * next_gear
                    new_yaw = self._wrap(
                        yaw + ds / wheelbase * math.tan(steer)
                    )
                    mid_yaw = self._wrap(0.5 * (yaw + new_yaw))

                    nx = x + ds * math.cos(mid_yaw)
                    ny = y + ds * math.sin(mid_yaw)

                    if not self._is_safe(nx, ny, new_yaw, cones):
                        continue

                    nxt = (nx, ny, new_yaw, next_gear)
                    nk = key(nxt)

                    # Penalize reversing and gear changes.
                    next_cost = cost + step
                    if next_gear < 0:
                        next_cost += 0.15

                    if next_cost >= best.get(nk, float("inf")):
                        continue

                    best[nk] = next_cost
                    counter += 1

                    heapq.heappush(
                        queue,
                        (
                            next_cost + heuristic(nxt),
                            next_cost,
                            counter,
                            nxt,
                            current_key,
                            (steer, next_gear),
                        ),
                    )

        if goal_key is None:
            raise RuntimeError(
                "No feasible U-turn found inside the mapped lanes. "
                "Vehicle will remain stopped."
            )

        # Reconstruct path.
        path = []
        gears_out = []
        cursor = goal_key

        while cursor != key(start):
            path.append(states[cursor])
            parent, control = parents[cursor]
            gears_out.append(control[1])
            cursor = parent

        path.reverse()
        gears_out.reverse()

        path.insert(0, start)
        gears_out.insert(0, 1)

        self.trajectory = path
        self.gears = gears_out
        self.index = 0

        self.state = UTurnState.TURN_FORWARD
        self.reason = "Collision-free U-turn trajectory found."

    # ---------------------------------------------------------
    # Tracking and return path
    # ---------------------------------------------------------

        
    def _advance(self, ego):
        if self.index >= len(self.trajectory):
            self._begin_return(ego)
            return

        tolerance = float(
            self.config.get("waypoint_tolerance_m", 0.20)
        )
        stop_threshold = float(
            self.config.get("stop_speed_threshold_mps", 0.05)
        )

        # A gear-change waypoint is a stationary duplicate pose inserted
        # by Hybrid A*. Hold this waypoint until the vehicle has stopped.
        if self.state in (
            UTurnState.SHIFT_TO_REVERSE,
            UTurnState.SHIFT_TO_FORWARD,
        ):
            if abs(ego.speed_mps) <= stop_threshold:
                self.index += 1
                if self.index >= len(self.trajectory):
                    self._begin_return(ego)
                    return

                next_gear = self.gears[self.index]
                self.state = (
                    UTurnState.TURN_REVERSE
                    if next_gear < 0
                    else UTurnState.TURN_FORWARD
                )
            self.last_state = ego
            return

        # x, y, _, _ = self.trajectory[self.index]
        # distance = math.hypot(ego.x - x, ego.y - y)
        # # Temporary waypoint diagnostic
        # if self.index == 30:
        #     next_gear = (
        #         self.gears[self.index + 1]
        #         if self.index + 1 < len(self.gears)
        #         else None
        #     )

            # print(
            #     f"[WAYPOINT DEBUG] "
            #     f"index={self.index} "
            #     f"distance={distance:.3f} "
            #     f"tolerance={tolerance:.3f} "
            #     f"current_gear={self.gears[self.index]} "
            #     f"next_gear={next_gear} "
            #     f"speed={ego.speed_mps:.3f}"
            # )

        # if distance < tolerance:
        #     self.index += 1

        #     if self.index >= len(self.trajectory):
        #         self._begin_return(ego)
        #         return

        #     # The newly selected waypoint may be a duplicate pose whose
        #     # incoming edge changes gear. Stop here before following it.
        #     if self.gears[self.index] != self.gears[self.index - 1]:
        #         self.state = (
        #             UTurnState.SHIFT_TO_REVERSE
        #             if self.gears[self.index] < 0
        #             else UTurnState.SHIFT_TO_FORWARD
        #         )
        #         self.last_state = ego
        #         return

        # Search a few upcoming waypoints to recover if the vehicle
# passes the current waypoint without entering its tolerance.
        search_end = min(self.index + 5, len(self.trajectory))

        current_gear = self.gears[self.index]

        # Never search across a gear transition.
        for j in range(self.index + 1, search_end):
            if self.gears[j] != current_gear:
                search_end = j
                break

        distances = [
            math.hypot(
                ego.x - self.trajectory[j][0],
                ego.y - self.trajectory[j][1],
            )
            for j in range(self.index, search_end)
        ]

        best_offset = int(np.argmin(distances))
        best_index = self.index + best_offset

        # Advance only if a later waypoint is meaningfully closer.
        if best_index > self.index and distances[best_offset] < distances[0]:
            self.index = best_index

        x, y, _, _ = self.trajectory[self.index]
        distance = math.hypot(ego.x - x, ego.y - y)

        if distance < tolerance:
            self.index += 1

        if self.index >= len(self.trajectory):
            self._begin_return(ego)
            return

        if self.gears[self.index] != self.gears[self.index - 1]:
            self.state = (
                UTurnState.SHIFT_TO_REVERSE
                if self.gears[self.index] < 0
                else UTurnState.SHIFT_TO_FORWARD
            )
            self.last_state = ego
            return

        if self.index >= len(self.trajectory):
            self._begin_return(ego)
            return

        new_gear = self.gears[self.index]
        self.state = (
            UTurnState.TURN_REVERSE
            if new_gear < 0
            else UTurnState.TURN_FORWARD
        )
        self.last_state = ego

    def _begin_return(self, ego):
        # After turning, follow the original road reference backwards.
        s, _ = self.road.reference.to_frenet(ego.x, ego.y)

        spacing = float(
            self.config.get("trajectory_step_m", 0.5)
        )

        samples = np.arange(
            s,
            max(-1e-6, 0.0),
            -spacing
        )

        if len(samples) < 2:
            self.state = UTurnState.COMPLETE
            return

        return_path = []

        for si in samples:
            x, y, heading = self.road.reference.to_world(
                float(si), 0.0
            )
            return_path.append(
                (float(x), float(y), self._wrap(heading + math.pi), 1)
            )

        return_path.append(
            (self.start_position[0], self.start_position[1],
             self._wrap(self.start_yaw + math.pi), -1)
        )

        self.trajectory = return_path
        # self.gears = [-1] * len(return_path)
        self.gears = [1] * len(return_path)
        self.index = 0
        self.state = UTurnState.RETURNING_HOME

    # ---------------------------------------------------------
    # Plan construction
    # ---------------------------------------------------------

    def _trajectory_result(self):
        points = self.trajectory
        i = min(self.index, len(points) - 1)
        gear = self.gears[min(i, len(self.gears) - 1)]

        # During a gear change, hold position. The requested gear is still
        # returned so CarlaPlant can engage it once speed is near zero.
        if self.state in (
            UTurnState.SHIFT_TO_REVERSE,
            UTurnState.SHIFT_TO_FORWARD,
        ):
            hold = self._hold_plan(self.last_state)
            return UTurnManeuver(
                plan=hold,
                reverse=gear < 0,
                state=self.state,
                reason=self.reason,
            )

        # Keep each MPC horizon within one gear segment. If a gear change is
        # approaching, include its stationary transition pose as the horizon
        # endpoint and command zero speed there.
        horizon_end = min(len(points), i + 12)
        transition_index = None
        for j in range(i + 1, horizon_end):
            if self.gears[j] != gear:
                transition_index = j
                horizon_end = j + 1
                break

        selected = points[i:horizon_end]
        if len(selected) < 2:
            selected = [points[i], points[i]]

        x = np.array([p[0] for p in selected], dtype=float)
        y = np.array([p[1] for p in selected], dtype=float)
        yaw = np.array([p[2] for p in selected], dtype=float)

        speed = (
            float(self.config.get("max_reverse_speed_mps", 1.0))
            if gear < 0
            else float(self.config.get("max_forward_turn_speed_mps", 1.5))
        )

        v = np.full(len(x), gear * speed, dtype=float)
        v[0] = gear * min(speed, 0.25)
        if transition_index is not None:
            v[-1] = 0.0

        ds = np.hypot(np.diff(x), np.diff(y))
        s = np.concatenate(([0.0], np.cumsum(ds)))

        d = np.zeros(len(x), dtype=float)
        for j in range(len(x)):
            _, d[j] = self.road.reference.to_frenet(
                float(x[j]), float(y[j])
            )

        kappa = np.zeros(len(x))
        if len(x) > 1:
            dyaw = np.diff(np.unwrap(yaw))
            ds_safe = np.maximum(ds, 1e-4)
            kappa[1:] = gear * dyaw / ds_safe

        plan = Plan(
            decision="PASS",
            reason="Hybrid A* U-turn trajectory",
            s=s,
            d=d,
            x=x,
            y=y,
            yaw=yaw,
            v=v,
            kappa=kappa,
            d_target=float(d[-1]),
        )

        return UTurnManeuver(
            plan=plan,
            reverse=gear < 0,
            state=self.state,
            reason=self.reason,
        )

    def _result(
        self, ego, completed=False, aborted=False, reason=""
    ):
        plan = self._hold_plan(ego)

        return UTurnManeuver(
            plan=plan,
            reverse=False,
            completed=completed,
            aborted=aborted,
            state=self.state,
            reason=reason,
        )

    def _hold_plan(self, ego):
        return Plan(
            decision="STOP",
            reason="U-turn controller holding position",
            s=np.zeros(2),
            d=np.zeros(2),
            x=np.array([ego.x, ego.x], dtype=float),
            y=np.array([ego.y, ego.y], dtype=float),
            yaw=np.array([ego.yaw, ego.yaw], dtype=float),
            v=np.zeros(2),
            kappa=np.zeros(2),
            d_target=0.0,
        )

    @staticmethod
    def _wrap(angle):
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
