"""Ordered local training targets from the measured rollout, independent of control.

A segment is a temporal interval with a directed horizontal window. Intersect it
with each relevant environment prism separately. Taking the hull of a union
would create unsupported space across walls, stair noses and table legs.
"""
import math

import numpy as np

from .environment import EPS
from .io import seal
from .navigation_geometry import clip_prism

from .navigation_profile import OPEN_HALF_M, WIDE_PASSAGE_HALF_M, Profile

LABEL_VERSION = 2
SCHEMA = "legoscene.navigation_corridor.3d.v2"
MAX_LENGTH_M = .50
OVERLAP_END_M = .08
FLAT_HALF_WIDTH_M = OPEN_HALF_M
PASSAGE_HALF_WIDTH_M = WIDE_PASSAGE_HALF_M
FIT_ERROR_M = .04


def _xy(values):
    return (np.round(values, 9) + 0.).tolist()


def _fit(xy):
    """Simplify in time order. Stop at reversals, even on a collinear path."""
    stack = [(0, len(xy) - 1)]
    while stack:
        i, j = stack.pop()
        start = xy[i]
        delta = xy[j] - start
        length = math.hypot(*delta)
        tangent = delta / length if length > EPS else np.array([1., 0.])
        pos = xy[i:j+1] - start
        s = np.maximum.accumulate(np.clip(pos @ tangent, 0., length))
        # A monotone projection penalizes a retraced portion as well as bends.
        residual = pos - s[:, None] * tangent
        error = np.hypot(*residual.T)
        k = int(error.argmax())
        if error[k] > FIT_ERROR_M and 0 < k < j-i:
            stack.extend(((i+k, j), (i, i+k)))
        else:
            yield i, j, s, length, tangent


def _segments(xy):
    edges = list(_fit(xy))
    offsets = np.zeros(len(xy))
    breaks = []
    total = 0.
    for i, j, s, length, tangent in edges:
        offsets[i:j+1] = total + s
        if length <= EPS and len(edges) > 1:
            continue
        n = max(1, math.ceil(length / MAX_LENGTH_M))
        for k in range(n):
            a, b = length * k / n, length * (k + 1) / n
            breaks.append((total+a, total+b, xy[i] + (.5*(a+b)) * tangent, tangent))
        total += length
    if not breaks:
        breaks.append((0., 0., xy[0], np.array([1., 0.])))
    return breaks, offsets


def _nested(small, large):
    vertices = np.asarray(small["vertices"])
    return bool((vertices @ np.asarray(large["A"]).T <= np.asarray(large["b"]) + 1e-8).all())


def _pieces(source, ids, center, direction, half_length, half_width):
    kept = []
    for name in sorted(ids):
        parent = source[name]
        cell = clip_prism(parent, center, direction, half_length, half_width)
        if cell is None or any(_nested(cell, other) for other in kept):
            continue
        kept = [other for other in kept if not _nested(other, cell)]
        cell.update(environment_cell_id=name, ceiling_limited=parent["ceiling_limited"],
                    clearance_is_lower_bound=parent["clearance_is_lower_bound"])
        kept.append(cell)
    return kept


def _passage(task, sources, center):
    # Use the actual support surfaces under this part of the walk. A journey
    # that changes floors still has ordinary flat approaches and exits.
    if task == "under_table":
        return "under_table"
    if task in ("upstairs", "downstairs") and sources:
        planes = np.asarray([cell["support_plane"] for cell in sources])
        if np.ptp(planes @ np.r_[center, 1.]) > .015 or np.any(np.linalg.norm(planes[:, :2], axis=1) > .05):
            return "stairs"
    return "flat"


def build_navigation_corridor(environment, environment_annotations, *, task, version=LABEL_VERSION):
    """Return a sealed training corridor and one time-aligned target per state.

    Progress is horizontal arc length on a simplified measured path. Time
    resolves overlapping segments, switchbacks and returns to the same point.
    Uncovered states retain an empty membership and are never snapped.
    """
    if type(version) is not int or version not in (1, LABEL_VERSION):
        raise ValueError("Unsupported navigation label version")
    rows = environment_annotations
    xyz = np.asarray([r["root_xyz_m"] for r in rows], float)
    if not rows or xyz.shape != (len(rows), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected a nonempty finite world-XYZ trajectory")
    if any(r["state_index"] != i or (i and not r["time_s"] > rows[i-1]["time_s"])
           for i, r in enumerate(rows)):
        raise ValueError("Navigation states must be ordered and time-aligned")
    source = {c["id"]: c for c in environment["cells"]}
    windows, progress = _segments(xyz[:, :2])
    segments, cells, labels = [], [], []
    profile = Profile(environment, rows, xyz, progress, task) if version == LABEL_VERSION else None
    chunks = _windows(windows, progress, rows, source, task, profile)
    for first, stop, a, b, center, direction, ids, kind, half_width, props in chunks:
        box_center = center
        if profile is not None:
            shift = .5*(props["left_extent_m"]-props["right_extent_m"])
            box_center = center + shift*np.array([-direction[1],direction[0]])
            props["path_center_xy_m"] = _xy(center)
            half_width = round(float(half_width), 8)
        half_length = (b - a) / 2 + OVERLAP_END_M
        pieces = _pieces(source, ids, box_center, direction, half_length, half_width)
        index = len(segments)
        memberships = [[] for _ in range(stop-first)]
        for piece in pieces:
            name = f"NAV{len(cells):05d}"
            piece.update(id=name, segment_index=index)
            if profile is not None:
                dx, dy, z = piece["support_plane"]
                piece["ceiling_plane"] = [dx, dy, round(z + piece["height_m"], 10)]
            cells.append(piece)
            inside = (xyz[first:stop] @ np.asarray(piece["A"]).T <= np.asarray(piece["b"]) + EPS).all(axis=1)
            for offset in np.flatnonzero(inside):
                if rows[first+offset]["covered"]:
                    memberships[offset].append(name)
        tangent = _xy(direction) if b-a > EPS else [0., 0.]
        segments.append(dict(segment_index=index, state_range=[first, stop], kind=kind,
                             progress_range_m=[round(a, 8), round(b, 8)],
                             center_xy_m=_xy(box_center), tangent_xy=tangent,
                             half_length_m=round(half_length, 8), half_width_m=half_width,
                             cell_ids=[c["id"] for c in pieces], **props))
        for i, active in enumerate(memberships, first):
            labels.append(dict(state_index=i, time_s=rows[i]["time_s"], root_xyz_m=rows[i]["root_xyz_m"],
                               progress_m=round(float(progress[i]), 8), tangent_xy=tangent,
                               segment_index=index, containing_cell_ids=active, covered=bool(active)))
            if profile is not None:
                labels[-1].update(profile.fields[i])
    if len(labels) != len(rows) or any((r["state_index"], r["covered"]) != (t["state_index"], t["covered"])
                                       for r, t in zip(rows, labels)):
        raise ValueError("Local navigation windows lost measured environment coverage")
    schema = SCHEMA if profile is not None else "legoscene.navigation_corridor.3d.v1"
    extra = dict(support_jumps=profile.jumps) if profile is not None else {}
    spec = seal(dict(schema_version=schema, **extra, task=task, position_frame="world_xyz_metres",
                     environment_identity=environment["identity"], state_count=len(rows),
                     path_length_xy_m=round(float(progress[-1]), 8),
                     parameters=dict(max_segment_length_m=MAX_LENGTH_M, extension_per_end_m=OVERLAP_END_M,
                                     flat_half_width_m=FLAT_HALF_WIDTH_M, passage_half_width_m=PASSAGE_HALF_WIDTH_M,
                                     path_fit_error_m=FIT_ERROR_M,
                                     **(profile.describe() if profile is not None else {})), segments=segments, cells=cells))
    return spec, labels


def _windows(windows, progress, rows, source, task, profile):
    # A shared knot can differ by one ULP after segment subdivision. Use a
    # single cut for both neighbours so a recorded state appears exactly once.
    cursor = 0
    for number, (a, b, center, direction) in enumerate(windows):
        first = cursor
        stop = int(np.searchsorted(progress, b)) if number+1 < len(windows) else len(rows)
        cursor = max(cursor, stop)
        if stop <= first:
            continue
        if profile is not None:
            yield from profile.split(first, stop, a, b, center, direction, progress)
            continue
        # Read-only replay of archived v1 labels for integrity checks.
        # Include neighbors in the overlap, but never pick cells from a
        # different visit to the same XY location on another floor.
        lo = int(np.searchsorted(progress, a - OVERLAP_END_M))
        hi = int(np.searchsorted(progress, b + OVERLAP_END_M, side="right"))
        ids = {name for r in rows[lo:hi] for name in r["containing_cell_ids"]}
        kind = _passage(task, [source[name] for name in sorted(ids)], center)
        half_width = FLAT_HALF_WIDTH_M if kind == "flat" else PASSAGE_HALF_WIDTH_M
        yield first, stop, a, b, center, direction, ids, kind, half_width, {}
