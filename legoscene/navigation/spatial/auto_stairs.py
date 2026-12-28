"""Join two LegoScene floor-grid routes through a configured stair connector."""

import copy
import math

import numpy as np

from ..locomotion.corridor import contains
from ..locomotion.run import validate_route
from ..paths import compute_goal_distances, restore_path
from .auto_floor import fit_floor_path
from .geometry import overlap_portal


def _grid_positions(cells, metadata):
    """Convert LegoScene [row, column] cells to world-space ground points."""
    cells = np.asarray(cells, dtype=float)
    xy = np.asarray(metadata["origin_xy_m"], dtype=float) + (cells[:, ::-1] + .5) * metadata["resolution_m"]
    return np.c_[xy, np.full(len(cells), metadata["elevation_m"])]


def _landing_paths(navigation, anchor, outward, anchor_cell, root_clearance, *, rng,
                   min_distance_m, max_distance_m, attempts):
    """Sample connected ground paths from the landing out onto a single floor."""
    metadata = navigation["metadata"]
    occupancy = navigation["occupancy"]
    edges = navigation["edges"]
    if not math.isclose(anchor[2], metadata["elevation_m"], abs_tol=.005):
        raise ValueError("Stair landing does not match the floor-map elevation")
    step = metadata["resolution_m"]
    free = np.argwhere(occupancy)
    free_xyz = _grid_positions(free, metadata)
    offset = free_xyz[:, :2] - anchor[:2]
    distance = np.linalg.norm(offset, axis=1)
    # The only off-grid motion is the final local link to the authored landing.
    # Keep that link short and within the existing connector end cell.
    nearby = np.flatnonzero((distance <= step * math.sqrt(2) + 1e-8)
                            & (offset @ outward >= -.15 * step))
    portals = [i for i in nearby if contains(anchor_cell, free_xyz[i] + [0., 0., root_clearance])]
    if not portals:
        raise ValueError(f"No free floor-map center at stair landing {anchor.tolist()}")
    bridges = {tuple(map(int, free[i])): float(distance[i]) for i in portals}
    distances, next_cells = compute_goal_distances(occupancy, edges, bridges)
    length = distances * step
    eligible = np.argwhere((distances >= 0) & (length >= min_distance_m - max(bridges.values()) - 1e-8)
                           & (length <= max_distance_m + 1e-8))
    if not len(eligible):
        raise ValueError(f"No connected endpoints in the requested distance band on floor {metadata['floor_index']}")
    endpoints = _grid_positions(eligible, metadata)
    positive = (endpoints[:, :2] - anchor[:2]) @ outward > .05
    eligible = eligible[positive]
    offsets = endpoints[positive, :2] - anchor[:2]
    if not len(eligible):
        raise ValueError(f"Floor {metadata['floor_index']} has no reachable endpoints beyond the landing")

    # Favor ends along the verified stair heading. Sample within each group
    # by seed and retain laterally displaced candidates as a fallback.
    shuffled = rng.permutation(len(eligible))
    lateral = np.abs(offsets @ np.array([-outward[1], outward[0]]))
    order = np.concatenate((shuffled[lateral[shuffled] <= .08], shuffled[lateral[shuffled] > .08]))
    tested = 0
    for index in order:
        destination = tuple(map(int, eligible[index]))
        grid_path = list(reversed(restore_path(destination, distances, next_cells)))
        bridge = grid_path[0]
        bridge_distance = bridges[bridge]
        planned_length = float(length[destination] + bridge_distance)
        if not min_distance_m - 1e-8 <= planned_length <= max_distance_m + 1e-8:
            continue
        points = _grid_positions(grid_path, metadata)
        points[:, 2] = anchor[2]
        # An offset of a few grid centimeters at the landing would create a
        # short extra waypoint and a needless turn. Fit from the exact anchor
        # through the first outgoing edge and certify that swept volume again.
        if len(points) > 1 and bridge_distance <= .10:
            points[0] = anchor
        else:
            points = np.vstack((anchor, points))
        direction = points[1, :2] - anchor[:2]
        if np.dot(direction, outward) <= 0.:
            continue
        yield points.tolist(), {"landing_cell": list(bridge), "sampled_cell": list(destination),
                                "floor_index": int(metadata["floor_index"]),
                                "grid_path_length_m": planned_length,
                                "checked_grid_path": [list(cell) for cell in grid_path]}
        tested += 1
        if tested == attempts:
            return


def _fit_landing_paths(paths, collision_objects, connector_cell, *, side, cell_prefix, half_extent_m,
                       clearance_m, half_width_m, min_half_width_m, end_pad_m):
    failures = []
    for points, source in paths:
        route_points = list(reversed(points)) if side == "start" else points
        try:
            result, cells = fit_floor_path(route_points, collision_objects,
                                           half_extent_m=half_extent_m, clearance_m=clearance_m,
                                           half_width_m=half_width_m, min_half_width_m=min_half_width_m,
                                           end_pad_m=end_pad_m, cell_prefix=cell_prefix)
        except ValueError as error:
            failures.append(str(error))
            continue
        adjacent = cells[-1] if side == "start" else cells[0]
        if overlap_portal(adjacent, connector_cell) is not None:
            return result, cells, source
        failures.append("fitted floor region does not overlap the connector landing")
    reason = failures[-1] if failures else "no aligned reachable grid routes"
    raise ValueError(f"Cannot fit the {side} floor route: {reason}")


def sample_stair_route(seed_entry, start_nav, goal_nav, collision_objects, *, rng,
                       min_distance_m=.25, max_distance_m=1.5, attempts=48,
                       half_width_m=.24, min_half_width_m=.10, end_pad_m=.22):
    """Return route, convex cells, and provenance for one sampled cross-floor task.

    Both endpoints come from separately checked LegoScene floor maps. The stair
    traversal between the landing anchors stays fixed to the configured seed.
    The caller should collision-certify the combined cells in the rollout USD.
    """
    if seed_entry["task"] not in ("upstairs", "downstairs"):
        raise ValueError("Cross-floor sampling requires an upstairs or downstairs connector")
    if not (math.isfinite(min_distance_m) and math.isfinite(max_distance_m)
            and 0. < min_distance_m <= max_distance_m and type(attempts) is int and attempts >= 1):
        raise ValueError("Cross-floor endpoint distances and attempt limit are invalid")
    if (start_nav["metadata"]["floor_index"], goal_nav["metadata"]["floor_index"]) != (
            seed_entry["start_floor"], seed_entry["goal_floor"]):
        raise ValueError("Start and goal maps must match the direction of the stair connector")

    route = copy.deepcopy(seed_entry["route"])
    corridor = seed_entry["corridor"]
    connector = route["waypoints"]
    points = np.asarray(connector, dtype=float)
    clearance = float(route["root_clearance_m"])
    start_vector = points[0, :2] - points[1, :2]
    goal_vector = points[-1, :2] - points[-2, :2]
    if min(np.linalg.norm(start_vector), np.linalg.norm(goal_vector)) < 1e-6:
        raise ValueError("Connector endpoints need a defined horizontal approach and exit direction")
    start_vector /= np.linalg.norm(start_vector)
    goal_vector /= np.linalg.norm(goal_vector)
    existing_ids = {cell["id"] for cell in corridor["cells"]}

    def sample_side(navigation, anchor, direction, cell, side):
        paths = _landing_paths(navigation, anchor, direction, cell, clearance, rng=rng,
                               min_distance_m=min_distance_m, max_distance_m=max_distance_m, attempts=attempts)
        prefix = "approach_" if side == "start" else "exit_"
        while any(cell_id.startswith(prefix) for cell_id in existing_ids):
            prefix = "auto_" + prefix
        return _fit_landing_paths(paths, collision_objects, cell, side=side,
                                  cell_prefix=prefix,
                                  half_extent_m=tuple(corridor["body_proxy_half_extent_m"]),
                                  clearance_m=corridor["additional_clearance_m"], half_width_m=half_width_m,
                                  min_half_width_m=min_half_width_m, end_pad_m=end_pad_m)

    first, first_cells, first_source = sample_side(start_nav, points[0], start_vector, corridor["cells"][0], "start")
    last, last_cells, last_source = sample_side(goal_nav, points[-1], goal_vector, corridor["cells"][-1], "goal")
    delta = np.asarray(first[1]) - first[0]
    route["start_yaw"] = math.atan2(delta[1], delta[0])
    route["waypoints"] = first[:-1] + connector + last[1:]
    route["status"] = "auto_sampled_cross_floor_geometry_only"
    route.pop("goal_region", None)
    if "progress_recovery" in route:
        route["progress_recovery"]["waypoints"] = [index + len(first) - 1
                                                   for index in route["progress_recovery"]["waypoints"]]
    validate_route(route)

    provenance = {"sampler": "native_floor_grid_shortest_paths_with_configured_stair_connector",
                  "connector_id": seed_entry["id"], "connector_waypoint_slice": [len(first) - 1, len(first) - 1 + len(connector)],
                  "start": first_source, "goal": last_source}
    return route, first_cells + copy.deepcopy(corridor["cells"]) + last_cells, provenance
