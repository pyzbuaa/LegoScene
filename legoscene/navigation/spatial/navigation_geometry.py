"""Clip one supported environment prism to a local window along a measured path."""

import math

import numpy as np
from shapely import intersection
from shapely.geometry import Polygon

from .environment import EPS


def _canonical(values):
    return (np.round(values, decimals=10) + 0.0).tolist()


def clip_prism(cell, center_xy, tangent_xy, half_length_m, half_width_m):
    """Return a convex world-XYZ prism or None for an empty/degenerate intersection.

    The horizontal footprint runs counterclockwise from its lexicographically
    first vertex. The lower vertices come first, followed by the matching
    upper ones. Distances along and across the path are horizontal metres.
    """
    center = np.asarray(center_xy, dtype=float)
    tangent = np.asarray(tangent_xy, dtype=float)
    extents = np.asarray([half_length_m, half_width_m], dtype=float)
    if (center.shape != (2,) or tangent.shape != (2,) or extents.shape != (2,)
            or not np.isfinite([center, tangent, extents]).all()):
        raise ValueError("Expected a finite horizontal navigation window")
    norm = math.hypot(*tangent)
    height = float(cell["height_m"])
    if norm == 0.0 or min(extents) <= 0.0 or height <= 0.0:
        return None
    along = tangent / norm
    side = np.array([-along[1], along[0]])
    u, v = along * extents[0], side * extents[1]
    window = Polygon(center + np.array([-u - v, u - v, u + v, -u + v]))
    source = Polygon(np.asarray(cell["vertices"], dtype=float)[:4, :2])
    # Both operands are convex. Snap far below the 1 µm label tolerance so
    # coincident faces produce stable vertices, then remove collinear points.
    clipped = intersection(source, window, grid_size=1e-9).convex_hull
    if clipped.geom_type != "Polygon" or clipped.area <= EPS**2:
        return None
    xy = np.round(np.asarray(clipped.exterior.coords)[:-1], decimals=9)
    if not clipped.exterior.is_ccw:
        xy = xy[::-1]
    xy = np.roll(xy, -np.lexsort((xy[:, 1], xy[:, 0]))[0], axis=0)
    length, width = np.ptp((xy - center) @ np.array([along, side]).T, axis=0)

    # Each counterclockwise edge has the outward normal (dy, -dx). The
    # two horizontal bounds follow the original support plane, even on ramps.
    plane = np.asarray(cell["support_plane"], dtype=float)
    lower = np.column_stack((xy, xy @ plane[:2] + plane[2]))
    upper = lower + [0., 0., height]
    edges = np.roll(xy, -1, axis=0) - xy
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    normals /= np.hypot(*normals.T)[:, None]
    up = np.array([-plane[0], -plane[1], 1.])
    a = np.vstack((np.column_stack((normals, np.zeros(len(xy)))), up, -up))
    b = np.r_[(normals * xy).sum(axis=1), plane[2] + height, -plane[2]]
    return dict(
        vertices=_canonical(np.vstack((lower, upper))),
        A=_canonical(a),
        b=_canonical(b),
        support_plane=plane.tolist(),
        height_m=height,
        length_xy_m=round(float(length), 10),
        width_m=round(float(width), 10),
        footprint_xy_m=_canonical(xy),
    )
