"""Lift a native LegoScene floor path into swept-volume Go2 corridor cells."""

import math

import numpy as np

from ..locomotion.build_corridor import certify, prism
from .geometry import overlap_portal


ROOT_HEIGHT_BAND_M = (.24, .58)
# The existing point follower stops within 0.12 m of its waypoint. Give it
# room to decelerate both before and after the sampled endpoint.
MIN_ENDPOINT_PAD_M = .15


def _moving_waypoints(points):
    """Remove duplicate turn states and coalesce only straight, forward pieces."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Expected a finite native path with at least two XYZ ground points")
    if not np.allclose(points[:, 2], points[0, 2], rtol=0, atol=1e-7):
        raise ValueError("A floor path must keep one ground elevation")
    waypoints = [points[0].copy()]
    for point in points[1:]:
        if np.linalg.norm(point[:2] - waypoints[-1][:2]) < 1e-7:
            continue
        if len(waypoints) > 1:
            before = waypoints[-1][:2] - waypoints[-2][:2]
            after = point[:2] - waypoints[-1][:2]
            cross = before[0] * after[1] - before[1] * after[0]
            if before @ after > 0 and abs(cross) <= 1e-7 * np.linalg.norm(before) * np.linalg.norm(after):
                waypoints[-1] = point.copy()
                continue
        waypoints.append(point.copy())
    if len(waypoints) < 2:
        raise ValueError("Native path contains turns or STOP only")
    return waypoints


def _segment_prism(cell_id, start, end, half_width, pad):
    """World-frame prism aligned with this section's original travel direction."""
    axis = end[:2] - start[:2]
    axis /= np.linalg.norm(axis)
    # Rows convert world XY coordinates to longitudinal/lateral coordinates.
    basis = np.array([axis, [-axis[1], axis[0]]])
    first = basis @ start[:2]
    last = basis @ end[:2]
    cell = prism(cell_id, "Floor route segment",
                 (first[0] - pad, last[0] + pad, first[1] - half_width, first[1] + half_width),
                 (0., 0.), float(start[2]), ROOT_HEIGHT_BAND_M)
    # Map both halfspace normals and ordered vertices back to the world.
    transform = np.eye(3)
    transform[:2, :2] = basis
    cell["A"] = (np.asarray(cell["A"]) @ transform).tolist()
    cell["vertices"] = (np.asarray(cell["vertices"]) @ transform).tolist()
    return cell


def fit_floor_path(points, collision_objects, *, half_extent_m=(.32, .32, .10), clearance_m=.03,
                   half_width_m=.24, min_half_width_m=.10, end_pad_m=.24, cell_prefix="F"):
    """Keep sampled endpoints and fit collision-free prisms around their polyline.

    The native planner has checked ground support for its own proxy. Here each
    candidate root volume is expanded by our Go2 envelope and checked again
    against composed USD collision geometry. A geometrically blocked route is
    rejected, since shrinking to the original small proxy would change the model.
    """
    body = np.asarray(half_extent_m, dtype=float)
    if (body.shape != (3,) or not np.isfinite(body).all() or np.any(body <= 0.)
            or not all(math.isfinite(v) for v in (clearance_m, half_width_m, min_half_width_m, end_pad_m))
            or clearance_m < 0. or not .05 <= min_half_width_m <= half_width_m
            or end_pad_m < MIN_ENDPOINT_PAD_M):
        raise ValueError("Invalid Go2 envelope, lateral corridor width or stopping clearance")
    if not collision_objects:
        raise ValueError("Building a floor corridor requires composed scene collision geometry")
    waypoints = _moving_waypoints(points)
    extent = body + clearance_m
    widths = list(dict.fromkeys(np.linspace(half_width_m, min_half_width_m, num=6)))
    pads = list(dict.fromkeys([end_pad_m, (end_pad_m + MIN_ENDPOINT_PAD_M) / 2, MIN_ENDPOINT_PAD_M]))
    cells = []
    for index, (start, end) in enumerate(zip(waypoints, waypoints[1:])):
        name = f"{cell_prefix}{index}"
        best = None
        last_collision = None
        for width in widths:
            for pad in pads:
                cell = _segment_prism(name, start, end, width, pad)
                result = certify([cell], collision_objects, extent)
                if result["passed"]:
                    best = cell
                    break
                last_collision = result["collisions"][0]["collider"]
            if best is not None:
                break
        if best is None:
            raise ValueError(f"No collision-free Go2 corridor for floor segment {index}: {last_collision}")
        if cells and overlap_portal(cells[-1], best) is None:
            raise ValueError(f"Floor corridor {cells[-1]['id']} cannot connect to {name}")
        cells.append(best)
    return [point.tolist() for point in waypoints], cells


def lift_floor_episode(episode, collision_objects, *, half_extent_m=(.32, .32, .10), clearance_m=.03,
                       root_clearance_m=.4, half_width_m=.24, min_half_width_m=.10, end_pad_m=.24):
    """Translate native [x, y, z, yaw] states for the existing Go2 collector.

    Initial yaw comes from the native episode. Its final viewing yaw remains
    provenance, because the current corridor follower uses a position goal.
    """
    states = np.asarray(episode["reference_states"], dtype=float)
    if states.ndim != 2 or states.shape[1] != 4 or len(states) < 2 or not np.isfinite(states).all():
        raise ValueError("Expected native reference states with finite [x,y,z,yaw]")
    if not ROOT_HEIGHT_BAND_M[0] < root_clearance_m < ROOT_HEIGHT_BAND_M[1]:
        raise ValueError("Go2 spawn clearance must be inside the root height band")
    waypoints, cells = fit_floor_path(states[:, :3], collision_objects, half_extent_m=half_extent_m,
                                     clearance_m=clearance_m, half_width_m=half_width_m,
                                     min_half_width_m=min_half_width_m, end_pad_m=end_pad_m)
    return {
        "instruction": "Navigate to the sampled goal.",
        "waypoints": waypoints,
        "root_clearance_m": root_clearance_m,
        "start_yaw": float(states[0, 3]),
        # Begin the next segment once aligned, to limit cutting a sharp corner.
        "turn_threshold_rad": .20,
        "native_goal_yaw_rad": float(states[-1, 3]),
    }, cells
