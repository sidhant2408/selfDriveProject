"""Closed-loop episode: observe -> plan (5 Hz) -> MPC (10 Hz) -> actuate -> tick (20 Hz).

Works with any plant exposing state() / apply(a, delta, v_next) / step() /
collision_events(): the offline KinematicPlant or the CARLA plant.

Per tick k (single owner, deterministic order):
    ego_k  = plant.state()                 # state of the frame just computed
    check termination on ego_k
    if k % plan_every == 0:  plan = planner.plan(ego_k, provider.get_cones(ego_k), ...)
    if k % ctrl_every == 0:  u = mpc.solve(ego_k, reference(plan))   (fallback brake on failure)
    plant.apply(u)                          # u held (zero-order hold) between MPC updates
    plant.step()                            # -> frame k+1
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .metrics import EpisodeMetrics
from .mpc import KinematicMPC, build_reference
from .planner import LocalPlanner, Plan
from .uturn import UTurnController, UTurnState


@dataclass
class EpisodeResult:
    outcome: str                 # GOAL | STOPPED | COLLISION | TIMEOUT
    summary: dict
    rows: list
    plans: list = field(default_factory=list)   # (t, Plan) snapshots, ~1 Hz


def run_episode(plant, provider, planner: LocalPlanner, mpc: KinematicMPC, road, scenario, geom,
                truth_cones, tick_dt: float, max_seconds: float, plan_every: int = 4,
                stop_stable_s: float = 2.0, on_tick=None,
                uturn_controller: UTurnController | None = None) -> EpisodeResult:
    ctrl_every = max(1, round(mpc.cfg.dt / tick_dt))
    metrics = EpisodeMetrics(truth_cones, road, scenario.corridors, geom)
    plan: Plan | None = None
    res = None
    plans = []
    still = 0
    outcome = "TIMEOUT"
    uturn_active = False
    reverse = False
    last_uturn_tag = None

    uturn_cfg = scenario.raw.get("uturn", {})
    uturn_enabled = bool(uturn_cfg.get("enabled", False))
    uturn_detection_distance_m = float(
        uturn_cfg.get("detection_distance_m", 15.0)
    )

    if uturn_enabled and uturn_controller is None:
        raise ValueError(
            "U-turn is enabled in the scenario, but no "
            "UTurnController was passed to run_episode()."
        )
    n_ticks = int(round(max_seconds / tick_dt))
    t_start = None
    for k in range(n_ticks):
        ego = plant.state()
        t_start = ego.timestamp_s if t_start is None else t_start
        t = ego.timestamp_s - t_start
        s, d = road.reference.to_frenet(ego.x, ego.y)

        plan_time = None

        # ---------------------------------------------------------
        # 1. Generate the normal driving plan
        # ---------------------------------------------------------
        if not uturn_active and (k % plan_every == 0 or plan is None):
            cones = provider.get_cones(ego)

            t0 = time.perf_counter()
            # plan = planner.plan(ego, cones, road, scenario.corridors)
            plan = planner.plan(
                    ego,
                    cones,
                    road,
                    scenario.corridors,
                    uturn_enabled=uturn_enabled,
                    uturn_detection_distance_m=uturn_detection_distance_m,
                )
            plan_time = time.perf_counter() - t0

            if k % (plan_every * 5) == 0:
                plans.append((t, plan))

            # -----------------------------------------------------
            # 2. Detect a complete closure and activate U-turn
            # -----------------------------------------------------
            if (
                uturn_enabled
                and plan.decision == "UTURN_REQUIRED"
                and not uturn_active
            ):
                uturn_controller.start(ego, road, scenario)
                uturn_active = True

        # ---------------------------------------------------------
        # 3. Let the U-turn controller take over when active
        # ---------------------------------------------------------
        active_plan = plan
        reverse = False

        if uturn_active:
            maneuver = uturn_controller.update(ego)
            if (maneuver.state, uturn_controller.index) != last_uturn_tag:
                last_uturn_tag = (maneuver.state, uturn_controller.index)
                print(
                    f"[UTURN] t={t:5.1f}s state={maneuver.state.name} "
                    f"segment={uturn_controller.index + 1}/{max(1, len(uturn_controller.segments))} "
                    f"reverse={maneuver.reverse} s={s:.1f} d={d:+.2f} "
                    f"| {maneuver.reason}"
                )

            active_plan = maneuver.plan
            reverse = maneuver.reverse

            if maneuver.aborted:
                outcome = "STOPPED"
                cmd = plant.apply(
                    -mpc.cfg.max_brake,
                    0.0,
                    0.0,
                    reverse=False,
                )

                break

        # ---------------------------------------------------------
        # 4. Run MPC using whichever plan is currently active
        # ---------------------------------------------------------
        fresh = k % ctrl_every == 0 or res is None

        if fresh:
            reference = build_reference(active_plan, ego, mpc.cfg)
            res = mpc.solve(ego, reference)

            if not res.ok:
                metrics.solver_failures += 1

        # ---------------------------------------------------------
        # 5. Apply the control, including the gear selection
        # ---------------------------------------------------------
        # Pre-steer while stopped at a cusp: put the wheels at the next
        # segment's initial lock so the car does not start with the wrong angle.
        if uturn_active and getattr(maneuver, "steer_hint", None) is not None:
            hint = max(-mpc.cfg.max_steer, min(mpc.cfg.max_steer, float(maneuver.steer_hint)))
            res.delta = hint
            mpc.last_u[1] = hint

        cmd = plant.apply(
            res.accel,
            res.delta,
            res.v_next,
            reverse=reverse,
        )
        row = metrics.update(
            t, ego, active_plan, res, cmd, plan_time, fresh
        )

        if on_tick:
            on_tick(k, ego, active_plan, res, row)

        # ---- termination (evaluated on the current, true state)

        # 1. Collision check applies to normal driving and U-turn driving.
        metrics.collision_events = list(plant.collision_events())

        if row["clearance_m"] < 0 or metrics.collision_events:
            outcome = "COLLISION"
            break

        # 2. U-turn completion is determined by the U-turn controller.
        if uturn_active:
            if maneuver.completed:
                outcome = "GOAL"
                break

        # 3. Normal scenarios retain their original goal condition.
        elif not uturn_enabled:
            if scenario.goal.contains(s, d):
                outcome = "GOAL"
                break

            # 4. Preserve the existing safe-stop behaviour.
            if plan.decision == "STOP" and abs(ego.speed_mps) < 0.05:
                still += 1

                if still * tick_dt >= stop_stable_s:
                    outcome = "STOPPED"
                    break
            else:
                still = 0

        plant.step()
    plans.append((metrics.rows[-1]["t_s"] if metrics.rows else 0.0, plan))
    summary = metrics.summary(outcome, tick_dt)
    return EpisodeResult(outcome, summary, metrics.rows, plans)


def expected_outcome(
    label: str | None,
    uturn_enabled: bool = False,
) -> str:
    """Evaluation-only expected outcome."""
    if uturn_enabled:
        return "GOAL"

    return "STOPPED" if label == "CLOSURE" else "GOAL"