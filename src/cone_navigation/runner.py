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


# def test_reverse_throttle(plant, tick_dt: float):
#     """Temporary CARLA-only reverse launch test."""
#     import carla
#     import math

#     ego = plant.ego
#     world = ego.get_world()
#     original_transform = ego.get_transform()

#     throttle_values = [0.25, 0.28, 0.30, 0.32, 0.35]
#     test_ticks = round(1.0 / tick_dt)

#     print("\n========== REVERSE THROTTLE TEST ==========")

#     try:
#         for throttle in throttle_values:
#             # Stop and reset before each trial.
#             ego.apply_control(carla.VehicleControl(
#                 throttle=0.0,
#                 brake=1.0,
#                 reverse=False,
#                 manual_gear_shift=False,
#             ))
#             world.tick()

#             ego.set_transform(original_transform)
#             ego.set_target_velocity(carla.Vector3D(0, 0, 0))
#             ego.set_target_angular_velocity(carla.Vector3D(0, 0, 0))

#             # Allow physics to settle while braking.
#             for _ in range(5):
#                 world.tick()

#             start = ego.get_transform().location

#             # Engage reverse at rest.
            
            
#             # Explicitly select reverse gear while holding the vehicle stationary.
#             ego.set_autopilot(False)

#             ego.apply_control(carla.VehicleControl(
#                 throttle=0.0,
#                 brake=1.0,
#                 steer=0.0,
#                 gear=-1,
#                 manual_gear_shift=True,
#             ))

#             # Wait for the gear selection to register.
#             # reverse_engaged = False

#             # for _ in range(20):
#             #     world.tick()
#             #     control = ego.get_control()

#             #     if control.manual_gear_shift and control.gear == -1:
#             #         reverse_engaged = True
#             #         break

#             # if not reverse_engaged:
#             #     print(
#             #         f"Throttle={throttle:.2f} | "
#             #         f"SKIPPED: reverse gear not selected | "
#             #         f"gear={ego.get_control().gear}"
#             #     )
#             #     continue

            
#             # Apply reverse selection and throttle together,
#             # matching the normal CARLA plant control method.
#             for _ in range(test_ticks):
#                 ego.apply_control(carla.VehicleControl(
#                     throttle=throttle,
#                     brake=0.0,
#                     steer=0.0,
#                     reverse=True,
#                     manual_gear_shift=False,
#                 ))
#                 world.tick()

#             applied = ego.get_control()




#             # Hold constant reverse throttle for one second.
#             # for _ in range(test_ticks):
#             #     ego.apply_control(carla.VehicleControl(
#             #         throttle=throttle,
#             #         brake=0.0,
#             #         steer=0.0,
#             #         reverse=True,
#             #         manual_gear_shift=False,
#             #     ))
#             #     world.tick()

#             end = ego.get_transform().location
#             velocity = ego.get_velocity()
#             forward = ego.get_transform().get_forward_vector()

#             signed_speed = (
#                 velocity.x * forward.x
#                 + velocity.y * forward.y
#                 + velocity.z * forward.z
#             )

#             displacement = math.sqrt(
#                 (end.x - start.x) ** 2 +
#                 (end.y - start.y) ** 2
#             )

#             applied = ego.get_control()

#             print(
#                 f"Throttle={throttle:.2f} | "
#                 f"Speed={signed_speed:+.3f} m/s | "
#                 f"Displacement={displacement:.3f} m | "
#                 f"Gear={applied.gear} | "
#                 f"Manual={applied.manual_gear_shift}"
#             )

#     finally:
#         ego.apply_control(carla.VehicleControl(
#             throttle=0.0,
#             brake=1.0,
#             steer=0.0,
#             reverse=False,
#         ))

#     print("========== TEST COMPLETE ==========\n")

def run_episode(plant, provider, planner: LocalPlanner, mpc: KinematicMPC, road, scenario, geom,
                truth_cones, tick_dt: float, max_seconds: float, plan_every: int = 4,
                stop_stable_s: float = 2.0, on_tick=None,
                uturn_controller: UTurnController | None = None) -> EpisodeResult:
    #     # TEMPORARY: reverse throttle calibration
    # test_reverse_throttle(plant, tick_dt)
    # raise SystemExit("Reverse throttle test finished.")

    ctrl_every = max(1, round(mpc.cfg.dt / tick_dt))
    ctrl_every = max(1, round(mpc.cfg.dt / tick_dt))
    metrics = EpisodeMetrics(truth_cones, road, scenario.corridors, geom)
    plan: Plan | None = None
    res = None
    plans = []
    still = 0
    outcome = "TIMEOUT"
    uturn_active = False
    reverse = False
    previous_reverse = None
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
        reverse_launch = False

        if uturn_active:
            maneuver = uturn_controller.update(ego)

            reverse_launch = (
                maneuver.state == UTurnState.TURN_REVERSE
            )
            print(
                f"[UTURN] state={maneuver.state} "
                f"index={uturn_controller.index}/"
                f"{len(uturn_controller.trajectory)} "
                f"reverse={maneuver.reverse} "
                f"completed={maneuver.completed} "
                f"aborted={maneuver.aborted} "
                f"reason={maneuver.reason} "
                f"speed={ego.speed_mps:.2f}"
            )

            active_plan = maneuver.plan
            reverse = maneuver.reverse
            reverse_launch = (
                maneuver.state == UTurnState.TURN_REVERSE
            )
        # Reset MPC warm-start when entering U-turn or changing gear.
            if previous_reverse is None or reverse != previous_reverse:
                mpc.reset()
                print(
                    f"[MPC RESET] reverse gear changed: "
                    f"{previous_reverse} -> {reverse}"
                )

            previous_reverse = reverse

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
        # U-turn gear transitions change the signed-velocity reference.
        # Never reuse an MPC solution computed for the previous gear.
        fresh = uturn_active or k % ctrl_every == 0 or res is None

        if fresh:
            reference = build_reference(active_plan, ego, mpc.cfg)
            if uturn_active and reverse and uturn_controller.index == 30:
                print("[UTURN REF DEBUG]")
                print(
                    f"ego: x={ego.x:.3f}, y={ego.y:.3f}, "
                    f"yaw={ego.yaw:.3f}, v={ego.speed_mps:.3f}"
                )

                for j in range(min(5, reference.shape[0])):
                    print(
                        f"  ref[{j}]: "
                        f"x={reference[j, 0]:.3f}, "
                        f"y={reference[j, 1]:.3f}, "
                        f"yaw={reference[j, 2]:.3f}, "
                        f"v={reference[j, 3]:.3f}"
                    )
            res = mpc.solve(ego, reference)

            if not res.ok:
                metrics.solver_failures += 1

        # ---------------------------------------------------------
        # 5. Apply the control, including the gear selection
        # ---------------------------------------------------------
        if reverse and abs(ego.speed_mps) < 0.10:
            print(
                f"[REVERSE-STOP] "
                f"ego_v={ego.speed_mps:+.3f} "
                f"ref_v0={res.reference[0, 3]:+.3f} "
                f"ref_v1={res.reference[1, 3]:+.3f} "
                f"mpc_accel={res.accel:+.3f} "
                f"mpc_v_next={res.v_next:+.3f} "
                f"solver_ok={res.ok} "
                f"status={res.status}"
            )
        
        
        
        # reverse_launch = (
        #         maneuver.state == UTurnState.TURN_REVERSE
        #     )
        cmd = plant.apply(
            res.accel,
            res.delta,
            res.v_next,
            reverse=reverse,
            reverse_launch=reverse_launch
        )
        if uturn_active and maneuver.reverse:
            print(
                f"[REVERSE DEBUG] "
                f"state={maneuver.state} "
                f"index={uturn_controller.index} "
                f"v_now={ego.speed_mps:+.3f} "
                f"accel={res.accel:+.3f} "
                f"v_next={res.v_next:+.3f} "
                f"throttle={cmd.get('throttle', float('nan')):.3f} "
                f"brake={cmd.get('brake', float('nan')):.3f} "
                f"reverse={reverse}"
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