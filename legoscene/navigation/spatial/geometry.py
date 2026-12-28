"""A 3-D overlap graph of certified convex body-root volumes, not a flying grid."""
import heapq
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from ..locomotion.corridor import contains


def overlap_portal(first, second, minimum_radius_m=.005):
    a = np.array(first["A"] + second["A"], dtype=float)
    b = np.array(first["b"] + second["b"], dtype=float)
    result = linprog([0, 0, 0, -1], A_ub=np.c_[a, np.linalg.norm(a, axis=1)], b_ub=b,
                     bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    if not result.success or result.x[3] < minimum_radius_m:
        return None
    return {"root_xyz_m": result.x[:3].tolist(), "inscribed_radius_m": float(result.x[3])}


def build_graph(cells):
    nodes = [{"id": cell["id"], "center_root_xyz_m": np.mean(cell["vertices"], axis=0).tolist()}
             for cell in cells]
    edges = []
    for i, first in enumerate(cells):
        for j in range(i + 1, len(cells)):
            portal = overlap_portal(first, cells[j])
            if portal:
                edges.append({"from": first["id"], "to": cells[j]["id"], **portal,
                              "cost_m": math.dist(nodes[i]["center_root_xyz_m"], nodes[j]["center_root_xyz_m"])})
    return {"nodes": nodes, "edges": edges}


def shortest_cell_path(graph, start, goal):
    adjacency = {node["id"]: [] for node in graph["nodes"]}
    for edge in graph["edges"]:
        adjacency[edge["from"]].append((edge["to"], edge["cost_m"]))
        adjacency[edge["to"]].append((edge["from"], edge["cost_m"]))
    pending, best = [(0., start, [start])], {start: 0.}
    while pending:
        cost, node, path = heapq.heappop(pending)
        if cost > best[node]:
            continue
        if node == goal:
            return path
        for other, weight in adjacency[node]:
            candidate = cost + weight
            if candidate < best.get(other, float("inf")):
                best[other] = candidate
                heapq.heappush(pending, (candidate, other, path + [other]))
    raise ValueError("No 3-D corridor connection between the selected endpoints")


def locate(cells, position):
    return [cell["id"] for cell in cells if contains(cell, position)]


def certify_seed(scene, route, cells, *, task, body_half_extent_m=(.32,.32,.1), clearance_m=.03,
                 collision_objects=None, layer_hashes=None):
    """Check new seed volumes against composed USD, including instance colliders.

    This is geometry validation of supplied volumes, not automatic volume search
    or a proof that the locomotion policy can traverse them.
    """
    from ..locomotion.corridor import geometry_digest, scene_layers, validate
    from ..locomotion.build_corridor import certify, collision_geometry
    scene=Path(scene).resolve()
    layers=scene_layers(scene) if layer_hashes is None else layer_hashes
    spec={"schema_version":1,"task":task,"position_frame":"world_root_xyz_metres",
          "representation":"ordered_overlapping_convex_polyhedra","scene":str(scene),
          "scene_composition_sha256":hashlib.sha256(json.dumps(layers).encode()).hexdigest(),
          "scene_layers_sha256":layers,
          "route_waypoints_sha256":hashlib.sha256(json.dumps(route["waypoints"],sort_keys=True).encode()).hexdigest(),
          "body_proxy_half_extent_m":list(body_half_extent_m),"additional_clearance_m":clearance_m,
          "articulated_leg_clearance_certified":False,"cells":cells}
    validate(spec)
    start=list(route["waypoints"][0]);start[2]+=route["root_clearance_m"]
    if not contains(cells[0],start):
        raise ValueError("Route start is outside its first new corridor cell")
    objects = collision_objects if collision_objects is not None else collision_geometry(scene)[0]
    spec["static_geometry_check"]=certify(cells,objects,[half+clearance_m for half in body_half_extent_m])
    spec["static_geometry_check"]["corridor_geometry_sha256"]=geometry_digest(spec)
    if not spec["static_geometry_check"]["passed"]:
        raise ValueError(f"New corridor intersects scene colliders: {spec['static_geometry_check']['collisions']}")
    return spec


def overhead_height(triangles, xy, ground_z):
    """Lowest triangle hit by the vertical ray over a ground position."""
    origins = triangles[:, 0, :]
    u = triangles[:, 1, :] - origins
    v = triangles[:, 2, :] - origins
    delta = np.asarray(xy) - origins[:, :2]
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    active = np.abs(determinant) > 1e-10
    inverse = np.divide(1., determinant, out=np.zeros_like(determinant), where=active)
    a = (delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) * inverse
    b = (u[:, 0] * delta[:, 1] - u[:, 1] * delta[:, 0]) * inverse
    z = origins[:, 2] + a * u[:, 2] + b * v[:, 2]
    hits = z[active & (a >= -1e-7) & (b >= -1e-7) & (a + b <= 1. + 1e-7) & (z > ground_z + .02)]
    return float(hits.min()) if len(hits) else None


# Keep both endpoint envelopes fully outside the table, with room beyond
# the projected leading and trailing edges of the static passage.
PASSAGE_ENDPOINT_BUFFER_M = .12


def certify_overhead_passage(prim_path, waypoints, collision_objects, envelope):
    """Confirm that a certified route actually crosses beneath the named collider."""
    parts = [obj for obj in collision_objects
             if obj["path"] == prim_path or obj["path"].startswith(prim_path + "/")]
    if not parts:
        raise ValueError(f"No enabled collision geometry for requested passage {prim_path}")
    path = np.asarray(waypoints, dtype=float)
    start, end = path[0], path[-1]
    lower = np.min([part["low"] for part in parts], axis=0)
    upper = np.max([part["high"] for part in parts], axis=0)
    if np.ptp(path[:, 2]) > .015:
        raise ValueError("The requested overhead passage must stay on one supported floor")
    # Match the candidate generator's roundoff tolerance at grid boundaries.
    margin = envelope.inflated_half_extent[:2] + PASSAGE_ENDPOINT_BUFFER_M - 1e-8
    forward = (start[:2] <= lower[:2] - margin) & (end[:2] >= upper[:2] + margin)
    reverse = (start[:2] >= upper[:2] + margin) & (end[:2] <= lower[:2] - margin)
    axes = np.flatnonzero(forward | reverse)
    if not len(axes):
        raise ValueError("Passage start and goal must clear opposite sides of the obstacle")
    axis = int(axes[np.argmax(abs(end[axes] - start[axes]))])
    triangles = np.concatenate([part["triangles"] for part in parts])
    step = .02
    hits = []
    for a, b in zip(path, path[1:]):
        for point in np.linspace(a, b, max(2, math.ceil(math.dist(a, b) / step) + 1)):
            if (point[:2] < lower[:2]).any() or (point[:2] > upper[:2]).any():
                continue
            height = overhead_height(triangles, point[:2], point[2])
            if height is not None:
                hits.append((float(point[axis]), height))
    if not hits or np.ptp([coordinate for coordinate, _ in hits]) < min(.18, (upper[axis] - lower[axis]) / 2):
        raise ValueError("The planned path does not travel beneath the requested obstacle")
    bottom = min(height for _, height in hits)
    roof_z = start[2] + envelope.root_band_m[1] + envelope.inflated_half_extent[2]
    if roof_z >= bottom:
        raise ValueError("The static passage envelope is too tall for the overhead opening")
    return {"prim_path": prim_path, "lower_xyz_m": lower.tolist(), "upper_xyz_m": upper.tolist(),
            "axis": axis, "direction": 1 if forward[axis] else -1, "floor_z_m": float(start[2]),
            "minimum_overhead_z_m": bottom, "max_root_z_under_m": float(start[2] + envelope.root_band_m[1]),
            "proxy_clearance_above_m": float(bottom - roof_z),
            "required_exit_clearance_m": float(envelope.inflated_half_extent[axis])}
