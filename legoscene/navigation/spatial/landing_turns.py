"""Rounded, convex route windows for observed switchback landings."""

from itertools import groupby

import numpy as np
from shapely import LineString, MultiPoint, Point, Polygon

from .io import seal
from .training_sections import EPS, refresh_sections
from .training_width import _clip, _dot2, _frame


def _turns(spec, rows):
    """Find a level run between two flights with opposite travel directions."""
    segments = spec["segments"]
    params = spec["parameters"]
    if not any(s["kind"] == "stairs" for s in segments):
        return
    progress = np.array([r["progress_m"] for r in rows])
    xy = np.asarray([r["root_xyz_m"][:2] for r in rows])
    for kind, group in groupby(segments, key=lambda s: s["kind"]):
        if kind != "flat":
            continue
        run = list(group)
        first, stop = run[0]["segment_index"], run[-1]["segment_index"] + 1
        if not first or stop == len(segments) or any(segments[j]["kind"] != "stairs" for j in (first-1, stop)):
            continue
        i, j = run[0]["state_range"][0], run[-1]["state_range"][1]
        if progress[j-1] - progress[i] < .4:
            continue
        parent = rows[i].get("environment_cell_id")
        if not parent or any(r.get("environment_cell_id") != parent for r in rows[i:j]):
            continue
        # Average travel over the approach and exit. The dog may pause or
        # rotate in place, so one instantaneous heading is unreliable.
        a = int(progress.searchsorted(progress[i]-1.2))
        b = min(len(rows)-1, int(progress.searchsorted(progress[j-1]+1.2)))
        if any(not r["covered"] or r.get("support_z_m") is None for r in rows[a:b+1]):
            continue
        z = rows[i]["support_z_m"]
        if any(abs(r["support_z_m"]-z) > EPS for r in rows[i:j]):
            continue
        dz = np.array([z-rows[i-1]["support_z_m"], rows[j]["support_z_m"]-z])
        if (dz.prod() <= 0 or min(abs(dz)) <= params["level_tolerance_m"]
                or max(abs(dz)) > params["max_step_m"] + EPS):
            continue
        approach, exit_dir = xy[i]-xy[a], xy[b]-xy[j-1]
        scale = np.linalg.norm(approach) * np.linalg.norm(exit_dir)
        if scale > EPS and approach @ exit_dir < -.3 * scale:
            yield first, stop, parent, z


def _caps(cell, segment, samples):
    """Sweep the midpoint of the *clipped* opening, even for asymmetric turns."""
    center, along, side = _frame(segment)
    xy = np.asarray(cell["footprint_xy_m"])
    local = Polygon(np.c_[_dot2(xy-center, along), _dot2(xy-center, side)])
    p = _dot2(np.array([r["root_xyz_m"][:2] for r in samples])-center, along)
    lo, hi = p.min(), p.max()
    _, low, _, high = local.bounds
    points = [xy]
    # Preserve the old overlap. Add inscribed 32-sided caps at the ends
    # and every knot of the piecewise linear transverse profile.
    for x in (lo, hi, *(x for x, _ in local.exterior.coords if lo < x < hi)):
        cut = local.intersection(LineString([(x, low-1.), (x, high+1.)]))
        if cut.length > EPS:
            origin = center + x*along + cut.centroid.y*side
            points.append(np.asarray(Point(origin).buffer(.5*cut.length, quad_segs=8).exterior.coords))
    return np.vstack(points)


def _trim(cell, parent, segment, hull, reach):
    _, along, _ = _frame(segment)
    # Replace only the two end planes. Reapply the exact environment
    # planes, including walls parallel to either end, and every taper,
    # floor and roof constraint. Never span two supports with one hull.
    a, b = np.asarray(cell["A"]), np.asarray(cell["b"])
    keep = (np.abs(a[:, 2]) > EPS) | (np.abs(_dot2(a[:, :2], along)) < 1.-1.e-8)
    a, b = a[keep], b[keep]
    poly = hull if hull.exterior.is_ccw else hull.reverse()
    ring = np.asarray(poly.exterior.coords)
    edges = np.diff(ring, axis=0)
    normals = edges[:, ::-1] * [1., -1.]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    limits = (normals * ring[:-1]).sum(axis=1)
    # A long level run must not turn into a room-wide channel. Each
    # window can grow longitudinally by at most the widest opening in this turn.
    xy = np.asarray(cell["footprint_xy_m"])
    ends = np.array([along, -along])
    extent = _dot2(xy[:, None], ends.T).max(axis=0) + reach
    footprint = np.asarray(parent["vertices"])[:4, :2]
    lateral = np.abs(a[:, 2]) < EPS
    base = dict(cell, A=a[~lateral].tolist(), b=b[~lateral].tolist(), footprint_xy_m=footprint.tolist())
    planes = (np.vstack((normals, ends, a[lateral, :2])), np.r_[limits, extent, b[lateral]])
    # Keep the environmental sides even where no cut is needed.
    base["A"].extend(parent["A"])
    base["b"].extend(parent["b"])
    new = _clip(base, planes, along, rebuild=True)
    if new is None:
        raise ValueError("Empty landing section")
    return new


def round_landings(spec, rows, environment):
    """Return the original evidence unchanged when there is no eligible turn."""
    if environment["identity"] != spec["environment_identity"]:
        raise ValueError("Landing environment does not match the navigation corridor")
    parents = {c["id"]: c for c in environment["cells"]}
    cells = {c["id"]: c for c in spec["cells"]}
    turns = []
    for first, stop, key, z in _turns(spec, rows):
        parent = parents[key]
        run = spec["segments"][first:stop]
        pieces = [cells[k] for s in run for k in s["cell_ids"]]
        if (any(abs(x-y) > EPS for x, y in zip(parent["support_plane"], (0., 0., z), strict=True))
                or any(c["environment_cell_id"] != key or not c.get("has_support")
                       or max(abs(v) for plane in ("floor_plane", "ceiling_plane")
                              for v in c[plane][:2]) > EPS for c in pieces)):
            continue
        # Adjacent windows share a turn envelope. Clip it independently
        # in each travel frame to keep all measured lateral constraints.
        reach = max(c["width_m"] for c in pieces)
        caps = []
        for s in run:
            for name in s["cell_ids"]:
                cell = cells[name]
                points = _caps(cell, s, rows[slice(*s["state_range"])])
                cap = MultiPoint(np.round(points, 10)).convex_hull
                caps.extend(_trim(cell, parent, s, cap, reach)["footprint_xy_m"])
        hull = MultiPoint(np.round(caps, 10)).convex_hull
        for s in run:
            for name in s["cell_ids"]:
                cells[name] = _trim(cells[name], parent, s, hull, reach)
        turns.append({"segment_range": [first, stop], "environment_cell_id": key})
    if not turns:
        return spec, rows
    out = dict(spec, cells=list(cells.values()), landing_turns=turns)
    out.pop("identity")
    result = refresh_sections(out, rows)
    for old, new in zip(rows, result, strict=True):
        if old["covered"] and any(abs(new[k]-old[k]) > EPS for k in ("left_clearance_m", "right_clearance_m")):
            raise ValueError("Landing cap changed a measured section")
    return seal(out), result
