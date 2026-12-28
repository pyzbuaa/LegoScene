"""Retain the transverse opening when a turning path crosses a tread edge.

A single tread can be only 28 cm deep. At a turn the normal of the measured
trajectory can point *along* the flight, so that depth is not the opening.
Use only directly connected tread pairs crossed in the recording. Never take
a convex hull across treads, bridge a gap, or import the return flight.
"""

import itertools
from collections import defaultdict
from copy import deepcopy

import numpy as np
from shapely import LineString, Polygon

from .environment import EPS
from .navigation_geometry import clip_prism
from .training_sections import _intervals, _reach


def _edge(a, b):
    # Environment footprints can overlap by 0.2 micrometres along a join.
    # Reject point contact, gaps, and superposed support surfaces.
    common = a.intersection(b)
    if common.length > 100 * EPS and common.area <= EPS * common.length:
        return common
    return None


def _observed_edges(rows, source, step):
    graph = defaultdict(set)
    for before, after in itertools.pairwise(rows):
        if not before["covered"] or not after["covered"]:
            continue
        i, j = before.get("environment_cell_id"), after.get("environment_cell_id")
        if i == j or i is None or j is None or j in graph[i]:
            continue
        x, y = source[i], source[j]
        p, q = x["support_plane"], y["support_plane"]
        if (
            max(abs(t) for t in (*p[:2], *q[:2])) > EPS
            or not EPS < abs(p[2] - q[2]) <= step + EPS
            or min(p[2] + x["height_m"], q[2] + y["height_m"]) <= max(p[2], q[2]) + EPS
        ):
            continue
        common = _edge(Polygon(np.asarray(x["vertices"])[:4, :2]), Polygon(np.asarray(y["vertices"])[:4, :2]))
        if common is None:
            continue
        crossing = LineString([before["root_xyz_m"][:2], after["root_xyz_m"][:2]])
        if crossing.distance(common) <= EPS:
            graph[i].add(j)
            graph[j].add(i)
    return graph


def _adjacent(pieces, candidates, graph, parents):
    shapes = {k: Polygon(c["footprint_xy_m"]) for k, c in pieces.items() if c is not None}
    return {
        k
        for k in candidates
        if k in shapes
        and any(_edge(shapes[k], shapes[a]) is not None for a in graph[k] & parents.keys() if a in shapes)
    }


def _bounds(cells, xyz, normals):
    intervals = [_intervals(c, xyz, normals) for c in cells]
    lo, hi = (np.stack([v[i] for v in intervals], axis=1) for i in (0, 1))
    return _reach(lo, hi), _reach(-hi, -lo)


def _expand(seg, samples, original, source, graph, cap, cells):
    parents = {original[k]["environment_cell_id"]: original[k] for k in seg["cell_ids"]}
    candidates = set().union(*(graph[k] for k in parents)) - parents.keys()
    u = np.asarray(seg["tangent_xy"], float)
    if not candidates or np.linalg.norm(u) < EPS:
        return
    u = u / np.linalg.norm(u)
    normal = np.array([-u[1], u[0]])
    center = np.asarray(seg["path_center_xy_m"])
    xyz = np.asarray([r["root_xyz_m"] for r in samples], float)
    normals = np.broadcast_to(normal, (len(xyz), 2))

    def crop(names, mid, half):
        return {k: clip_prism(source[k], mid, u, seg["half_length_m"], half) for k in sorted(names)}

    # Measure full sections first. A narrow v2 clipping window may itself have
    # ended at the current tread. Preserve the original longitudinal bounds.
    cap = max(cap, seg["left_extent_m"], seg["right_extent_m"])
    trial = crop(parents.keys() | candidates, center, cap)
    adjacent = _adjacent(trial, candidates, graph, parents)
    if not adjacent or any(trial[k] is None for k in parents):
        return
    left, right = _bounds([trial[k] for k in sorted(adjacent | parents.keys())], xyz, normals)
    old_left, old_right = _bounds(parents.values(), xyz, normals)
    if not ((left > old_left + EPS) | (right > old_right + EPS)).any():
        return
    offsets = (xyz[:, :2] - center) @ normal
    lmax = max(seg["left_extent_m"], round(float((left + offsets).max()), 8))
    rmax = max(seg["right_extent_m"], round(float((right - offsets).max()), 8))
    mid = center + normal * 0.5 * (lmax - rmax)
    width = 0.5 * (lmax + rmax)
    final = crop(parents.keys() | adjacent, mid, width)
    added = _adjacent(final, adjacent, graph, parents)
    if not added or any(final[k] is None for k in parents):
        return
    for k, old in parents.items():
        old.update(final[k])
    for k in sorted(added):
        piece = final[k]
        plane = piece["support_plane"]
        name = f"STAIR{len(cells):05d}"
        piece.update(
            id=name,
            segment_index=seg["segment_index"],
            environment_cell_id=k,
            ceiling_limited=source[k]["ceiling_limited"],
            clearance_is_lower_bound=source[k]["clearance_is_lower_bound"],
            ceiling_plane=[*plane[:2], round(plane[2] + piece["height_m"], 10)],
            source="adjoining_tread",
        )
        seg["cell_ids"].append(name)
        cells.append(piece)
    seg.update(
        left_extent_m=lmax, right_extent_m=rmax, half_width_m=width, center_xy_m=np.round(mid, 9).tolist()
    )


def expand_stair_sections(nav, rows, environment):
    """Return an intermediate object for motion fitting with the source identity.

    The input stays sealed. The caller seals the derived corridor after fitting
    and refreshes membership against its final half-spaces.
    """
    if environment["identity"] != nav["environment_identity"] or len(rows) != nav["state_count"]:
        raise ValueError("Stair environment or state binding mismatch")
    new = deepcopy(nav)
    stairs = [s for s in new["segments"] if s["kind"] == "stairs"]
    if not stairs:
        return new
    source = {c["id"]: c for c in environment["cells"]}
    step = environment.get("max_step_m", nav["parameters"].get("max_step_m", 0.06))
    cap = nav["parameters"].get("passage_half_width_m", 1.0)
    graph = _observed_edges(rows, source, step)
    original = {c["id"]: c for c in new["cells"]}
    for seg in stairs:
        first, stop = seg["state_range"]
        _expand(seg, rows[first:stop], original, source, graph, cap, new["cells"])
    return new
