"""Transverse sections of final training cells, measured at the recorded root.

The endpoints are boundaries of the local training volume, which can include
a route window. They are not promises of clearance for the entire robot.
"""

import numpy as np

EPS = 1.0e-6


def _intervals(cell, xyz, normal):
    """Intersect p + t*n with all half-spaces, including non-horizontal roofs."""
    a, b = np.asarray(cell["A"], float), np.asarray(cell["b"], float)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or len(a) < 4
        or b.shape != (len(a),)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.all(np.linalg.norm(a, axis=1) > 0.0)
    ):
        raise ValueError("Invalid training half-spaces")
    slopes = normal @ a[:, :2].T
    slack = b - xyz @ a.T
    inside = (slack >= -EPS).all(axis=1)
    # A measured root can lie within the label tolerance of a shared face.
    # Clamp only its round-off residual, never bridge a real opening or hole.
    slack[inside] = np.maximum(slack[inside], 0.0)
    parallel = np.abs(slopes) < 1.0e-10
    t = slack / np.where(parallel, 1.0, slopes)
    lo = np.where(~parallel & (slopes < 0), t, -np.inf).max(axis=1)
    hi = np.where(~parallel & (slopes > 0), t, np.inf).min(axis=1)
    valid = (hi >= lo - EPS) & ~np.any(parallel & (slack < -EPS), axis=1)
    return np.where(valid, lo, np.inf), np.where(valid, hi, -np.inf), inside


def _reach(lo, hi):
    """Positive extent of the interval union connected to zero, one per row."""
    order = np.argsort(lo, axis=1)
    starts = np.take_along_axis(lo, order, axis=1)
    ends = np.take_along_axis(hi, order, axis=1)
    extent = np.maximum.accumulate(np.c_[np.zeros(len(lo)), ends], axis=1)
    # Before interval j we can reach extent[j]. Stop at the first true gap.
    gaps = starts > extent[:, :-1] + EPS
    first_gap = np.argmax(np.c_[gaps, np.ones(len(lo), dtype=bool)], axis=1)
    return extent[np.arange(len(lo)), first_gap]


def _section(rows, cells, first, index):
    xyz = np.asarray([r["root_xyz_m"] for r in rows], float)
    tangent = np.asarray([r["tangent_xy"] for r in rows], float)
    if (
        xyz.shape != (len(rows), 3)
        or tangent.shape != (len(rows), 2)
        or not np.isfinite(xyz).all()
        or not np.isfinite(tangent).all()
    ):
        raise ValueError("Invalid measured position or tangent")
    # Match the FK reference frame for a stationary recording.
    tangent[np.linalg.norm(tangent, axis=1) < EPS] = [1.0, 0.0]
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    names = {c["id"]: j for j, c in enumerate(cells)}
    lo = np.empty((len(rows), len(cells)))
    hi = np.empty_like(lo)
    inside = np.empty(lo.shape, dtype=bool)
    for j, cell in enumerate(cells):
        lo[:, j], hi[:, j], inside[:, j] = _intervals(cell, xyz, normal)
    left, right = _reach(lo, hi), _reach(-hi, -lo)
    for j, row in enumerate(rows):
        ids = row["containing_cell_ids"]
        if (
            row["state_index"] != first + j
            or row["segment_index"] != index
            or bool(ids) != row["covered"]
            or len(set(ids)) != len(ids)
            or any(k not in names or not inside[j, names[k]] for k in ids)
        ):
            raise ValueError(f"Invalid training membership at state {first + j}")
        if row["covered"]:
            # Widening a stair turn can add a second valid tread at a join.
            row["containing_cell_ids"] = [cells[k]["id"] for k in np.flatnonzero(inside[j])]
        for side, distance in (("left", left[j]), ("right", right[j])):
            key = f"{side}_clearance_m"
            row.setdefault("source_" + key, row.get(key))
            if row["covered"] and not np.isfinite(distance):
                raise ValueError("Unbounded training section")
            row[key] = round(float(distance), 8) if row["covered"] else None


def refresh_sections(spec, rows):
    """Return new annotations after clipping the motion volumes and table legs.

    Only the assigned [first, stop) segment participates. Include all its cells,
    even those not containing the root, if they touch its connected section.
    """
    try:
        return _refresh(spec, rows)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Malformed training geometry or row") from exc


def _refresh(spec, rows):
    result = [dict(r) for r in rows]
    lookup = {c["id"]: c for c in spec["cells"]}
    if spec["state_count"] != len(rows) or len(lookup) != len(spec["cells"]):
        raise ValueError("Invalid training cell IDs or state count")
    first = 0
    used = set()
    for index, segment in enumerate(spec["segments"]):
        start, stop = segment["state_range"]
        ids = segment["cell_ids"]
        if (
            segment["segment_index"] != index
            or start != first
            or not start < stop <= len(rows)
            or len(set(ids)) != len(ids)
            or any(k not in lookup or lookup[k]["segment_index"] != index for k in ids)
        ):
            raise ValueError(f"Invalid training segment {index}")
        _section(result[first:stop], [lookup[k] for k in ids], first, index)
        first = stop
        used.update(ids)
    if first != len(rows) or used != set(lookup):
        raise ValueError("Incomplete training segments")
    return result
