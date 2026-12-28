"""Scene-only convex labels in world coordinates, not allowable body-centre positions.

An ordered path chooses a connected part of the scene. Neither its tracking error
nor the size, height or speed of a particular robot enters the region expansion.
"""

from collections import defaultdict
import hashlib
import json
import math

import numpy as np
import shapely as sh
from shapely.geometry import LineString, Polygon
from shapely.ops import substring

from .io import identity, seal, verify_identity
from ..locomotion.build_corridor import inside_closed_mesh

SCHEMA = "legoscene.environment_corridor.3d.v1"
EPS = 1e-6
RESOLUTION = 1e-7
# Ignore sub-millimetre mesh seams only when adding optional lateral tiers.
MIN_SIDE_GAP_M = 1.0e-3


def route_digest(waypoints):
    """Use the same waypoint fingerprint as the existing scene/route manifest."""
    return hashlib.sha256(json.dumps(waypoints, sort_keys=True, allow_nan=False).encode()).hexdigest()


def composition_digest(layers):
    return hashlib.sha256(json.dumps(layers).encode()).hexdigest()


def _runs(line, shape):
    """Distances along one straight seed. A contact at a single point has no length."""
    for part in sh.get_parts(line.intersection(shape)):
        if part.length > EPS:
            a, b = sh.line_locate_point(line, sh.points([part.coords[0], part.coords[-1]]))
            yield min(a, b), max(a, b)


def _slices(intervals, length):
    cuts = sorted({0.0, length} | {v for a, b, _ in intervals for v in (a, b)})
    for lo, hi in zip(cuts, cuts[1:]):
        if hi - lo > EPS:
            mid = (lo + hi) / 2
            yield lo, hi, [v for a, b, v in intervals if a <= mid <= b]


def _rectangle(origin, along, side, bounds):
    lo, hi, right, left = bounds
    return np.asarray(
        [origin + along * s + side * u for s, u in ((lo, right), (hi, right), (hi, left), (lo, left))]
    )


def _add_footprint(fits, corners):
    """Retain maximal fitted footprints on the same support and ceiling."""
    candidate = Polygon(corners)
    if any(Polygon(old).buffer(EPS).covers(candidate) for old in fits):
        return
    local = candidate.buffer(EPS)
    fits[:] = [old for old in fits if not local.covers(Polygon(old))]
    fits.append(corners)


class _Footprint:
    """Test the whole strip, including its interior, against a spatial index."""

    def __init__(self, floor, tree, floor_limits, height):
        self.floor = floor
        self.tree = tree
        self.bounds = floor.bounds
        self.limits = floor_limits
        self.height = height

    def covers(self, region):
        if not self.floor.covers(region):
            return False
        # Touching surfaces are allowed. Test the open interior so an exact
        # flush contact with a jamb does not invalidate the next section.
        if region.geom_type == "Polygon":
            interior = region.buffer(-2e-7, join_style="mitre")
            if interior.is_empty:
                interior = region
        else:
            interior = substring(region, 1.0e-7, region.length - 1.0e-7)
        ids = self.tree.query(interior, predicate="intersects")
        return not np.any(self.limits[ids] < self.height - EPS)


def _expand(free, a, b, *, axial=False, span=None, end_first=False):
    """Maximize each face against the actual polygon, including holes, to sub-micron precision."""
    distance = math.hypot(*(b - a))
    along = (b - a) / distance
    if axial:
        # A slanted line crossing two parallel edges can have no width in
        # its own frame. Fit the support-aligned bounding box of both ends.
        along = np.eye(2)[np.argmax(abs(b - a))] * np.sign((b - a)[np.argmax(abs(b - a))])
    side = np.array([-along[1], along[0]])
    x0, y0, x1, y1 = free.bounds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) - a
    s, t = (np.sum(corners * axis, axis=1) for axis in (along, side))
    limits = [s.min(), s.max(), t.min(), t.max()]
    # An aligned seed is a line. Computing its zero lateral span by dot product
    # can make an invalid sliver polygon on CPUs using fused operations.
    lateral = (b - a) @ side if axial else 0.0
    bounds = [0.0, (b - a) @ along if axial else distance, min(0.0, lateral), max(0.0, lateral)]
    if span is not None:
        extent, first, last = span
        ends = np.sum((np.asarray(extent.coords) - a) * along, axis=1)
        if first:
            limits[0] = min(0.0, ends.min())
        if last:
            limits[1] = max(bounds[1], ends.max())

    def covered(extents):
        xy = _rectangle(a, along, side, extents)
        region = LineString(xy[:2]) if extents[2] == extents[3] else Polygon(xy)
        return free.covers(region)

    if not covered(bounds):
        raise ValueError("Ground reference crosses a barrier or unsupported surface")
    # First maximize the common clear width of the cross sections. Then extend
    # the resulting strip in both longitudinal directions to the next boundary.
    for i in (1, 0, 2, 3) if end_first else (2, 3, 0, 1):
        good, bad = bounds[i], limits[i]
        bounds[i] = bad
        if covered(bounds):
            continue
        while abs(good - bad) > RESOLUTION:
            bounds[i] = (good + bad) / 2
            if covered(bounds):
                good = bounds[i]
            else:
                bad = bounds[i]
        bounds[i] = good
    if bounds[3] - bounds[2] <= 10 * EPS:
        raise ValueError("No positive environmental opening around the ground reference")
    return _rectangle(a, along, side, bounds)


def _cell(index, footprint, plane, height, capped):
    # World-Z column over the true supporting plane. Adjacent treads meet on
    # a face, without inventing a sloping floor or bridging a missing tread.
    ux, uy = (footprint[1] - footprint[0]), (footprint[3] - footprint[0])
    length, width = math.hypot(*ux), math.hypot(*uy)
    axis, side = ux / length, uy / width
    floor = footprint @ plane[:2] + plane[2]
    lower = np.c_[footprint, floor]
    top = lower + [0.0, 0.0, height]
    up = np.array([-plane[0], -plane[1], 1.0])
    A = np.vstack((np.c_[np.array([axis, -axis, side, -side]), np.zeros(4)], up, -up))
    b = [
        axis @ footprint[1],
        -axis @ footprint[0],
        side @ footprint[3],
        -side @ footprint[0],
        plane[2] + height,
        -plane[2],
    ]

    # Canonicalise numerical noise and signed zero well below the geometric
    # tolerance so equivalent CPU implementations give stable label hashes.
    def canonical(values):
        return (np.round(values, decimals=10) + 0.0).tolist()

    return dict(
        id=f"ENV{index:04d}",
        A=canonical(A),
        b=canonical(b),
        vertices=canonical(np.vstack((lower, top))),
        support_plane=canonical(plane),
        length_xy_m=canonical(length),
        width_m=canonical(width),
        height_m=float(height),
        ceiling_limited=not capped,
        clearance_is_lower_bound=True,
    )


def _parts(objects):
    """Keep convex collider hulls separate. A concave mesh may include several legs
    and a tabletop in one prim; do not close its openings with one convex hull.
    """
    for i, obj in enumerate(objects):
        tri = np.asarray(obj["triangles"], float)
        pts = tri.reshape(-1, 3)
        if obj["closed"] and len(tri) <= 160:
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            dots = normals @ pts.T - np.sum(normals * tri[:, 0], axis=1)[:, None]
            eps = np.linalg.norm(normals, axis=1) * 1e-7
            if not np.any((dots.min(1) < -eps) & (dots.max(1) > eps)):
                yield i, pts
                continue
        for face in tri:
            yield i, face


def support_layers(supports):
    """Merge adjacent triangles on each physical supporting plane."""
    layers = []
    faces = defaultdict(list)
    for tri, plane in zip(supports.faces, supports.planes, strict=True):
        faces[tuple(plane.round(8) + 0.0)].append(Polygon(tri[:, :2]))
    for p, group in sorted(faces.items()):
        for surface in sh.get_parts(sh.union_all(group, grid_size=1e-7)):
            if surface.area > EPS**2:
                layers.append((np.array(p), surface))
    return layers


class EnvironmentBuilder:
    """Build a support-bounded union of convex volumes from collision meshes.

    A finite survey height bounds regions with no observed ceiling. It is always
    reported separately from actual obstructions, and is configurable per scene.
    """

    def __init__(self, supports, objects, *, max_step_m=0.06, survey_height_m=4.0):
        if not (0 < max_step_m < survey_height_m < math.inf):
            raise ValueError("Invalid surface transition or height limit")
        self.max_step, self.cap = float(max_step_m), float(survey_height_m)
        self.objects = objects
        self.low = np.array([o["low"] for o in objects], dtype=float).reshape(-1, 3)
        self.high = np.array([o["high"] for o in objects], dtype=float).reshape(-1, 3)
        self.layers = support_layers(supports)
        self.surfaces = sh.STRtree([p for _, p in self.layers])
        self.parts = list(_parts(objects))
        self.outlines = []
        for _, cloud in self.parts:
            geom = sh.multipoints(cloud[:, :2]).convex_hull
            # Vertical mesh faces have zero projected area but still partition a room.
            self.outlines.append(geom if geom.area > 1e-14 else geom.buffer(2 * EPS))
        self.tree = sh.STRtree(self.outlines)
        # Convex cooking can split one object into dozens of USD hulls.
        # Recover the source object's extent for low-passage segmentation only.
        self.owners = defaultdict(list)
        for j, (i, _) in enumerate(self.parts):
            self.owners[objects[i]["path"].split("/Hulls/")[0]].append(j)
        self._ranges, self._polygons = {}, {}

    def _limits(self, layer):
        if layer not in self._ranges:
            plane, floor = self.layers[layer]
            local = {}
            for j in self.tree.query(floor, predicate="intersects"):
                xyz = self.parts[j][1]
                h = xyz[:, 2] - xyz[:, :2] @ plane[:2] - plane[2]
                if h.max() > EPS and h.min() < self.cap:
                    local[int(j)] = (float(h.min()), float(h.max()))
            self._ranges[layer] = local
        return self._ranges[layer]

    def _free(self, layer, height):
        if layer not in self._polygons:
            surface = self.layers[layer][1].buffer(1.0e-7, join_style="mitre")
            sh.prepare(surface)
            limits = np.full(len(self.outlines), math.inf)
            for j, (lo, _) in self._limits(layer).items():
                limits[j] = lo
            self._polygons[layer] = (surface, limits)
        surface, limits = self._polygons[layer]
        return _Footprint(surface, self.tree, limits, height)

    def _supports(self, start, end):
        line = LineString([start[:2], end[:2]])
        spans = []
        for k in self.surfaces.query(line, predicate="intersects"):
            plane, floor = self.layers[k]
            for a, b in _runs(line, floor):
                spans.append((a, b, int(k)))
        for a, b, active in _slices(spans, line.length):
            mid = start + (end - start) * ((a + b) / 2 / line.length)

            def error(k):
                p = self.layers[k][0]
                return float(p[:2] @ mid[:2] + p[2] - mid[2])

            # A base floor may also lie directly under a staircase.
            if not active:
                raise ValueError("Gap in the supporting surface")
            layer = min(active, key=lambda k: (abs(error(k)), -error(k)))
            p = self.layers[layer][0]
            endpoints = start + np.array([a, b])[:, None] / line.length * (end - start)
            residuals = endpoints[:, :2] @ p[:2] + p[2] - endpoints[:, 2]
            if max(abs(residuals)) > self.max_step + EPS:
                raise ValueError("Ground reference does not follow a supported level")
            yield layer, substring(line, a, b)

    def _sections(self, layer, line):
        # Start a new vertical interval at an overhead edge (door lintel,
        # bridge or tabletop). Never use an average along the line.
        limits = self._limits(layer)
        spans = []
        groups = defaultdict(list)
        for j in self.tree.query(line, predicate="intersects"):
            if j not in limits or limits[j][0] <= EPS:
                continue
            path = self.objects[self.parts[j][0]]["path"]
            if "/Hulls/" in path:
                if any(_runs(line, self.outlines[j])):
                    groups[path.split("/Hulls/")[0]].append(limits[j][0])
            else:
                for a, b in _runs(line, self.outlines[j]):
                    spans.append((a, b, limits[j][0]))
        for key in groups:
            # Use the lowest suspended element over the route. Legs
            # touching the support are lateral obstructions, not a ceiling.
            parts = [j for j in self.owners[key] if j in limits]
            height = min(groups[key])
            footprint = sh.geometrycollections([self.outlines[j] for j in parts]).convex_hull
            for a, b in _runs(line, footprint):
                spans.append((a, b, height))
        pieces = []
        for a, b, ceilings in _slices(spans, line.length):
            h = min(ceilings, default=self.cap)
            if pieces and abs(h - pieces[-1][2]) <= EPS:
                pieces[-1][1] = b
            else:
                pieces.append([a, b, h])
        for a, b, h in pieces:
            yield substring(line, a, b), h, (a > EPS, b < line.length - EPS)

    def _side_opening(self, layer, footprint, height):
        # A suspended shelf may limit a tall box while leaving a wider low
        # opening. Keep the tall core and expand again to that geometric soffit.
        band = Polygon(footprint).buffer(5 * EPS)
        limits = self._limits(layer)
        candidates = [
            limits[j][0]
            for j in self.tree.query(band, predicate="intersects")
            if j in limits and MIN_SIDE_GAP_M <= limits[j][0] < height - EPS
        ]
        return max(candidates, default=None)

    def _check_solid(self, cell):
        # A hollow projection of the vertical faces of a solid could otherwise
        # admit an entirely enclosed seed. Face crossings were excluded by _free.
        center = np.mean(cell["vertices"], axis=0)
        candidates = np.flatnonzero(np.all((self.low < center) & (self.high > center), axis=1))
        for i in candidates:
            o = self.objects[i]
            if (
                o["closed"]
                and np.all(center > o["low"])
                and np.all(center < o["high"])
                and inside_closed_mesh(center, o["triangles"])
            ):
                raise ValueError("Environment corridor lies inside a closed collider")

    def build(self, path_xyz, *, scene_composition_sha256, route_waypoints_sha256,
              scene_layers_sha256=None):
        path = np.asarray(path_xyz, float)
        if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError("A finite XYZ ground path with at least two points is required")
        cells = []
        for start, end in zip(path, path[1:]):
            if np.linalg.norm(end[:2] - start[:2]) <= EPS:
                raise ValueError("A route must progress horizontally")
            for layer, support in self._supports(start, end):
                plane = self.layers[layer][0]
                for section, height, bounded in self._sections(layer, support):
                    free = self._free(layer, height)
                    # Local windows keep a doorway from squeezing an entire hall.
                    # Every face can expand up to the boundaries of the free polygon.
                    n = max(1, math.ceil(section.length / 0.75))
                    for u, v in zip(np.arange(n) / n, np.arange(1, n + 1) / n):
                        a, b = np.asarray(section.coords)
                        first, last = a + (b - a) * u, a + (b - a) * v
                        # Oblique doorways and corners need both the local and
                        # the scene-axis fit; both must contain the seed.
                        fits = []
                        for axial in [False, True] if np.min(abs(b - a)) > EPS else [False]:
                            try:
                                corners = _expand(free, first, last, axial=axial, span=(section, *bounded))
                            except ValueError:
                                continue
                            _add_footprint(fits, corners)
                        if np.linalg.norm(path[-1, :2] - last) < EPS:
                            # At a destination also capture the available stopping
                            # space ahead. Width-first alone can end at the seed.
                            try:
                                extra = _expand(free, first, last, span=(section, *bounded), end_first=True)
                            except ValueError:
                                extra = None
                            if extra is not None:
                                _add_footprint(fits, extra)
                        if not fits:
                            raise ValueError(f"No supported environment volume at {first} to {last}")
                        for corners in fits:
                            h = height
                            for tier in range(3):
                                cell = _cell(len(cells), corners, plane, h, h >= self.cap)
                                if not cells or not np.allclose(
                                    cell["vertices"], cells[-1]["vertices"], atol=3e-5, rtol=0
                                ):
                                    self._check_solid(cell)
                                    cells.append(cell)
                                if tier == 2:
                                    break
                                below = self._side_opening(layer, corners, h)
                                if below is None:
                                    break
                                side = self._free(layer, below)
                                axial = abs(np.linalg.det([corners[1] - corners[0], last - first])) > EPS
                                try:
                                    wider = _expand(side, first, last, axial=axial, span=(section, *bounded))
                                except ValueError:
                                    break
                                if Polygon(corners).buffer(2 * RESOLUTION).covers(Polygon(wider)):
                                    break
                                corners, h = wider, below
        result = dict(
                schema_version=SCHEMA,
                position_frame="world_xyz_metres",
                scene_composition_sha256=scene_composition_sha256,
                route_waypoints_sha256=route_waypoints_sha256,
                ground_path_sha256=identity(path.tolist()),
                max_step_m=self.max_step,
                survey_height_m=self.cap,
                cells=cells,
                geometry_sha256=identity(cells),
        )
        if scene_layers_sha256 is not None:
            result["scene_layers_sha256"] = scene_layers_sha256
        return validate_environment(seal(result))


def validate_environment(spec):
    verify_identity(spec, SCHEMA)
    cells = spec["cells"]
    if (
        spec["position_frame"] != "world_xyz_metres"
        or not cells
        or not 0.0 < spec["max_step_m"] < spec["survey_height_m"] < math.inf
        or spec["geometry_sha256"] != identity(cells)
    ):
        raise ValueError("Invalid environment corridor geometry")
    if "scene_layers_sha256" in spec:
        if composition_digest(spec["scene_layers_sha256"]) != spec["scene_composition_sha256"]:
            raise ValueError("Environment scene manifest is inconsistent")
    previous = None
    for i, c in enumerate(cells):
        vertices = np.asarray(c["vertices"], float)
        p = np.asarray(c["support_plane"], float)
        if (
            c["id"] != f"ENV{i:04d}"
            or vertices.shape != (8, 3)
            or p.shape != (3,)
            or not np.isfinite(vertices).all()
            or not np.isfinite(p).all()
            or not 0.0 < c["height_m"] <= spec["survey_height_m"]
        ):
            raise ValueError("Invalid environment cell")
        xy = vertices[:4, :2]
        poly = Polygon(xy)
        u, v = xy[1] - xy[0], xy[3] - xy[0]
        # The stored vertices are rounded to 10 decimal places. Include
        # the corresponding absolute dot-product error for thin valid cells.
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        orthogonality_tolerance = EPS * nu * nv + 2e-10 * (nu + nv)
        if (
            not poly.is_valid
            or poly.area <= EPS**2
            or abs(u @ v) > orthogonality_tolerance
            or np.linalg.norm(xy[0] + xy[2] - xy[1] - xy[3]) > EPS
        ):
            raise ValueError("Empty environment footprint")
        expected = _cell(i, xy, p, c["height_m"], c["height_m"] >= spec["survey_height_m"])
        if (
            c["ceiling_limited"] != expected["ceiling_limited"]
            or not c["clearance_is_lower_bound"]
            or any(
                not np.allclose(expected[k], c[k], atol=1e-7, rtol=0.0)
                for k in ("vertices", "A", "b", "width_m", "length_xy_m")
            )
            or np.any(np.asarray(c["A"]) @ vertices.T > np.asarray(c["b"])[:, None] + EPS)
        ):
            raise ValueError("Inconsistent environment half-spaces or dimensions")
        if previous is not None:
            other, q = previous
            portal = poly.buffer(EPS).intersection(other.buffer(EPS))
            if portal.is_empty or portal.length < 10 * EPS:
                raise ValueError("Disconnected or point-only environment transition")
            x, y = portal.representative_point().coords[0]
            if abs((p - q) @ [x, y, 1.0]) > spec["max_step_m"] + 5 * EPS:
                raise ValueError("Environment transition crosses disconnected levels")
        previous = poly, p
    return spec


def locate_environment(spec, positions):
    """Return all geometric memberships. A shared face may give two labels."""
    pos = np.asarray(positions, float)
    if pos.ndim != 2 or pos.shape[1] != 3 or not np.isfinite(pos).all():
        raise ValueError("Expected a finite N x 3 array of world positions")
    result = [[] for _ in pos]
    for c in spec["cells"]:
        inside = (pos @ np.asarray(c["A"]).T <= np.asarray(c["b"]) + EPS).all(axis=1)
        for i in np.flatnonzero(inside):
            result[i].append(c["id"])
    return result
