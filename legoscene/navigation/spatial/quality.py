"""Separate physical completion from the suitability of a demonstration."""
import numpy as np

from .io import local_file, read_lines

VERSION = 1
MAX_ROLLBACK_M = 0.25


def recovery_used(row):
    control = row.get("corridor") or {}
    return bool(row.get("progress_recovery_active") or row.get("stochastic_recovery_active")
                or row.get("front_step_assist") or row.get("rear_step_assist")
                or control.get("turn_recovery_active") or control.get("reverse_turn_recovery")
                or control.get("landing_recovery"))


def _rollback(xy, indices, waypoints):
    """Largest retreat from a running maximum within a single directed leg.

    A planned landing turn changes the axis. A body yaw change during a stall
    must not change this axis or erase previously made progress.
    """
    if len(waypoints) < 2:
        return 0.
    delta = np.diff(np.asarray(waypoints, float)[:, :2], axis=0)
    axes = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-8)
    maximum = 0.
    start = 0
    for stop in [*list(np.flatnonzero(np.diff(indices)) + 1), len(indices)]:
        leg = indices[start]
        if 0 < leg <= len(axes):
            along = xy[start:stop] @ axes[leg - 1]
            maximum = max(maximum, float((np.maximum.accumulate(along) - along).max()))
        start = stop
    return maximum


def assess(task, rows):
    """Screen before generating any text. Preserve every raw state for audits."""
    from .route_language import _legs

    if len(rows) < 2:
        raise ValueError("Trajectory quality needs at least two states")
    xyz = np.asarray([r["root_state"][:3] for r in rows], float)
    if xyz.shape != (len(rows), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid measured XYZ")
    route = task.get("route", {}).get("waypoints")
    if not route:
        route = task.get("navigation_source", {}).get("corridor_ground_path_xyz_m", [])
    # Older logs without segment IDs cannot disambiguate a planned U-turn.
    # For a single leg only, anchored endpoints make the axis unambiguous.
    anchored = (len(route) == 2 and np.linalg.norm(xyz[0, :2] - route[0][:2]) < .25
                and np.linalg.norm(xyz[-1, :2] - route[-1][:2]) < .25)
    indices = np.array([r.get("waypoint_index", int(anchored)) for r in rows], dtype=int)
    rollback = _rollback(xyz[:, :2], indices, route)
    recovered = sum(map(recovery_used, rows))
    uncovered = sum((r.get("corridor") or {}).get("inside") is False for r in rows)
    sign = {"upstairs": 1, "downstairs": -1}.get(task["task"])
    opposite = bool(sign and any(rise == -sign for _, _, rise in _legs(xyz, True)))
    reasons = []
    if rows[-1].get("action_kind") != "stop" or any(r.get("failure_reason") for r in rows):
        reasons.append("incomplete_motion")
    if recovered:
        reasons.append("recovery_used")
    if rollback > MAX_ROLLBACK_M + 1e-8:
        reasons.append("excessive_rollback")
    if opposite:
        reasons.append("reverse_stair_leg")
    if uncovered:
        reasons.append("outside_environment")
    return dict(version=VERSION, accepted=not reasons, reasons=reasons,
                state_count=len(rows), recovery_states=recovered, uncovered_states=uncovered,
                max_rollback_m=round(rollback, 6), rollback_limit_m=MAX_ROLLBACK_M)


def require_clean(task, rows):
    report = assess(task, rows)
    if not report["accepted"]:
        raise ValueError("Trajectory quality rejected: " + ", ".join(report["reasons"]))
    return report


def assess_observation(task, base, episode):
    folder = local_file(base, episode["directory"])
    return assess(task, read_lines(local_file(folder, "steps.jsonl")))
