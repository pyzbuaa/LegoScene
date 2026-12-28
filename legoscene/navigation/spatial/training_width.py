"""Route-local taper for the training stream. Never grow the input free space.

Profile coordinates are *horizontal* progress and signed displacement from
the fitted route axis. Use connected root-height sections, not the bounding
box of all the convex pieces, which can extend past a table leg or a wall.
"""

import math

import numpy as np
from shapely import Polygon

from .io import seal
from .training_sections import EPS, refresh_sections

# Maximum change of the nominal total width per metre of horizontal route progress.
MAX_SPAN_RATE = 1.20


def _dot2(points, axis):
    # Separate operations keep BLAS/FMA choices from changing the last bits
    # of portable JSON coordinates, including near-parallel intersections.
    return points[..., 0] * axis[0] + points[..., 1] * axis[1]


def _frame(segment):
    u = np.asarray(segment["tangent_xy"], float)
    length = math.hypot(*u)
    u = u / length if length > EPS else np.array([1., 0.])
    return np.asarray(segment["path_center_xy_m"]), u, np.array([-u[1], u[0]])


def _profile(spec, rows, rate):
    """Limit width in both travel directions, independent of turn orientation.

    A return flight can swap left and right in a few centimetres. Carrying a
    left blockage into the new right-handed frame can collapse the corridor.
    Propagate the span, then fit the two boundaries to each local opening.
    """
    p = np.asarray([r["progress_m"] for r in rows])
    if not np.isfinite(p).all() or (np.diff(p) < 0).any():
        raise ValueError("Expected ordered finite navigation progress")
    breaks = [t for s in spec["segments"] for t in s["progress_range_m"]]
    knots, ids = np.unique(np.r_[p, breaks], return_inverse=True)
    cap = np.full(len(knots), np.inf)
    pairs = ids[len(p):].reshape(-1, 2)
    apertures = []
    for s, (i, j) in zip(spec["segments"], pairs, strict=True):
        center, _, normal = _frame(s)
        first, stop = s["state_range"]
        active = [r for r in rows[first:stop] if r["covered"]]
        if not active:
            apertures.append((np.inf, np.inf))
            continue
        offsets = _dot2(np.array([r["root_xyz_m"][:2] for r in active]) - center, normal)
        left = offsets + [r["left_clearance_m"] for r in active]
        right = -offsets + [r["right_clearance_m"] for r in active]
        # Retain each sampled root even when a normal grazes a tread edge.
        # Only the window gets this reserve, never the actual obstacle planes.
        a = max(left.min(), offsets.max() + 4*EPS, 0.)
        b = max(right.min(), -offsets.min() + 4*EPS, 0.)
        if not np.isfinite(a+b):
            raise ValueError("Invalid lateral limits")
        apertures.append((a, b))
        cap[i:j+1] = np.minimum(cap[i:j+1], a+b)
    # Repeated samples at one progress coordinate have no expansion budget.
    # Two sweeps give min_j(width[j] + rate * abs(s - s[j])).
    cap = np.minimum.accumulate(cap - rate * knots) + rate * knots
    cap = np.minimum.accumulate((cap + rate * knots)[::-1])[::-1] - rate * knots
    return cap, pairs, apertures


def _allocate(width, aperture):
    """Use the free side if an opening is asymmetric around the path."""
    left, right = aperture
    a = np.clip(.5 * width, max(0., width-right), left)
    return np.array([a, max(0., width-a)])


def _planes(segment, start, end, peak, rate, samples):
    """Intersect rising, plateau and falling limits to keep each piece convex."""
    center, along, side = _frame(segment)
    half = .5 * np.ptp(segment["progress_range_m"])
    result = []
    for j, normal in enumerate((side, -side)):
        result.append((normal, peak[j]))
        for at, sign in ((start, -1), (end, 1)):
            rise = (peak-at).sum()
            if peak[j] > at[j] + EPS:
                slope = rate * (peak[j] - at[j]) / rise
                result.append((normal + sign * slope * along, at[j] + slope * half))
    a = np.asarray([pair[0] for pair in result])
    b = np.asarray([pair[1] for pair in result]) + _dot2(a, center)
    # A fitted route can extend slightly beyond an endpoint (slip or a
    # reversal). Never trim an observed root out of its original cell.
    xy = [r["root_xyz_m"][:2] for r in samples if r["covered"]]
    if xy:
        b = np.maximum(b, _dot2(np.asarray(xy)[:, None], a.T).max(axis=0) + 2*EPS)
    norm = np.sqrt(a[:, 0]**2 + a[:, 1]**2)
    return a / norm[:, None], b / norm


def _clip(cell, planes, along, *, rebuild=False):
    """Clip only in XY. Original half spaces and both vertical faces survive."""
    xy = np.asarray(cell["footprint_xy_m"], float)
    a, b = planes
    use = (_dot2(xy[:, None], a.T) - b).max(axis=0) > 1.e-9
    if not rebuild and not use.any():
        return cell
    a, b = a[use], b[use]
    for axis, limit in zip(a, b):
        distance = _dot2(xy, axis) - limit
        inside = distance <= 0
        if inside.all():
            continue
        if not inside.any():
            return None
        points = []
        for i, ok in enumerate(inside):
            if ok != inside[i-1]:
                t = distance[i-1] / (distance[i-1] - distance[i])
                points.append(xy[i-1] + t * (xy[i] - xy[i-1]))
            if ok:
                points.append(xy[i])
        xy = np.asarray(points)
    # Remove duplicate boundary vertices. Never join different source cells.
    shape = Polygon(xy).convex_hull
    if shape.geom_type != "Polygon" or shape.area < 1.e-13:
        return None
    xy = np.asarray(shape.exterior.coords)[:-1]
    if not shape.exterior.is_ccw:
        xy = xy[::-1]
    xy = np.roll(xy, -np.lexsort((xy[:, 1], xy[:, 0]))[0], axis=0)
    floor = cell.get("floor_plane") or cell["support_plane"]
    roof = cell["ceiling_plane"]
    lo = _dot2(xy, floor) + floor[2]
    hi = _dot2(xy, roof) + roof[2]
    vertices = np.vstack((np.c_[xy, lo], np.c_[xy, hi]))
    A = np.vstack((cell["A"], np.c_[a, np.zeros(len(a))]))
    rhs = np.r_[cell["b"], b]
    if (vertices @ A.T > rhs + EPS).any() or (hi <= lo).any():
        raise ValueError("Taper exceeds the input training polytope")
    sizes = [np.ptp(_dot2(xy, axis)) for axis in (along, [-along[1], along[0]])]
    span = hi - lo
    return dict(cell, vertices=vertices.tolist(), footprint_xy_m=xy.tolist(),
                A=A.tolist(), b=rhs.tolist(), height_range_m=[float(span.min()), float(span.max())],
                height_m=float(span.min()), length_xy_m=float(sizes[0]), width_m=float(sizes[1]))


def taper_width(spec, rows, *, rate=MAX_SPAN_RATE):
    """Fit route windows after all stair, motion and overhead intersections."""
    if type(rate) not in (int, float) or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive finite taper rate")
    cap, pairs, apertures = _profile(spec, rows, rate)
    if not np.isfinite(cap).any():
        return spec, rows
    lookup = {c["id"]: c for c in spec["cells"]}
    cells, segments = [], []
    for s, (i, j), aperture in zip(spec["segments"], pairs, apertures, strict=True):
        start, end, peak = [_allocate(w, aperture) for w in (cap[i], cap[j], cap[i:j+1].max())]
        planes = _planes(s, start, end, peak, rate, rows[slice(*s["state_range"])])
        center, along, normal = _frame(s)
        pieces = [_clip(lookup[name], planes, along) for name in s["cell_ids"]]
        kept = [c for c in pieces if c is not None]
        cells.extend(kept)
        left, right = peak
        segments.append(dict(s, cell_ids=[c["id"] for c in kept],
                             taper_start_m=start.tolist(), taper_end_m=end.tolist(),
                             left_extent_m=float(left), right_extent_m=float(right),
                             center_xy_m=(center + .5 * (left-right) * normal).tolist(),
                             half_width_m=float((left+right)/2)))
    out = dict(spec, segments=segments, cells=cells,
               width_taper={"max_span_change_m_per_m": float(rate), "source_identity": spec["identity"]})
    out.pop("identity")
    result = refresh_sections(out, rows)
    ids = {c["id"] for c in cells}
    for old, new in zip(rows, result, strict=True):
        if not set(new.get("height_cell_ids", ())) <= ids:
            raise ValueError("Taper lost a height reference")
        if new["covered"] and any(new[k] > old[k] + EPS for k in ("left_clearance_m", "right_clearance_m")):
            raise ValueError("Taper increased measured clearance")
    return seal(out), result
