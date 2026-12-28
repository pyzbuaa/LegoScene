"""Connected, robot-supported XYZ navigation from composed USD collision surfaces."""
import fnmatch
import heapq
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull, cKDTree

from ..locomotion.build_corridor import clips_triangle, inside_closed_mesh


BODY_HALF_EXTENT_M = (.32, .32, .10)
CLEARANCE_M = .03
ROOT_BAND_M = (.24, .58)
MIN_TURN_SPACE_M = .06
# Include a roof exactly at the requested height. This one-micrometre
# tolerance covers float32 USD coordinates and the triangle clipping epsilon.
HEADROOM_TOLERANCE_M = 1e-6


@dataclass(frozen=True)
class BodyEnvelope:
    """Pose-specific conservative body dimensions shared by graph and corridor checks."""

    half_extent_m: tuple = BODY_HALF_EXTENT_M
    clearance_m: float = CLEARANCE_M
    root_band_m: tuple = ROOT_BAND_M
    root_height_m: float = .4

    def __post_init__(self):
        half = tuple(float(x) for x in self.half_extent_m)
        band = tuple(float(x) for x in self.root_band_m)
        if (len(half) != 3 or len(band) != 2 or not np.isfinite((*half, *band, self.clearance_m, self.root_height_m)).all()
                or min(half) <= 0 or self.clearance_m <= 0 or band[0] <= half[2] + self.clearance_m
                or not band[0] < self.root_height_m < band[1]):
            raise ValueError("Body envelope needs positive dimensions, ground clearance and an interior nominal root height")
        object.__setattr__(self, "half_extent_m", half)
        object.__setattr__(self, "root_band_m", band)

    @property
    def inflated_half_extent(self):
        return np.asarray(self.half_extent_m) + self.clearance_m


class Supports:
    """Only semantically marked walking surfaces contribute support."""

    def __init__(self, objects, patterns, grade):
        faces = []
        self.horizontal_patches = []
        for item in objects:
            if not any(fnmatch.fnmatchcase(item["path"], pattern) for pattern in patterns):
                continue
            triangles = item["triangles"].copy()
            vectors = triangles[:, 1:] - triangles[:, :1]
            normals = np.cross(vectors[:, 0], vectors[:, 1])
            if item["closed"]:
                # Closed USD triangle meshes can use either winding convention.
                # Hull-derived triangles have individually unordered vertices.
                low, high = item["low"], item["high"]
                direction = np.einsum("ij,ij->i", normals, triangles.mean(1) - (low + high) / 2)
                reverse = direction < 0
                triangles[reverse] = triangles[reverse][:, [0, 2, 1]]
                normals[reverse] *= -1
                valid = normals[:, 2] > 1e-9
            else:
                reverse = normals[:, 2] < 0
                triangles[reverse] = triangles[reverse][:, [0, 2, 1]]
                normals[reverse] *= -1
                valid = normals[:, 2] > 1e-9
            valid &= np.linalg.norm(normals[:, :2], axis=1) <= grade * normals[:, 2]
            faces.extend(triangles[valid])
            horizontal = triangles[valid & (np.ptp(triangles[:, :, 2], axis=1) < 1e-7)]
            heights = np.round(horizontal[:, 0, 2], 6)
            for height in np.unique(heights):
                patch = horizontal[heights == height].reshape(-1, 3)
                self.horizontal_patches.append((patch.min(axis=0), patch.max(axis=0)))
        if not faces:
            raise ValueError("No upward walkable surfaces matched walkable_prim_patterns")
        self.faces = np.array(faces)
        self.low = self.faces.min(axis=1)
        self.high = self.faces.max(axis=1)
        edges = np.roll(self.faces[:, :, :2], -1, axis=1) - self.faces[:, :, :2]
        self.inward = np.stack((-edges[:, :, 1], edges[:, :, 0]), axis=-1)
        self.inward /= np.linalg.norm(self.inward, axis=-1, keepdims=True)
        self.offset = -np.einsum("ijk,ijk->ij", self.inward, self.faces[:, :, :2])
        self.planes = np.linalg.solve(
            np.concatenate((self.faces[:, :, :2], np.ones((len(faces), 3, 1))), axis=2),
            self.faces[:, :, 2, None],
        ).squeeze(-1)

    def rasterize(self, spacing):
        points = set()
        for i, (low, high) in enumerate(zip(self.low, self.high)):
            first = np.ceil((low[:2] - 1e-7) / spacing).astype(int)
            last = np.floor((high[:2] + 1e-7) / spacing).astype(int)
            ij = np.stack(np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(first, last)),
                                      indexing="ij"), axis=-1).reshape(-1, 2)
            xy = ij * spacing
            inside = (xy @ self.inward[i].T + self.offset[i] >= -1e-7).all(axis=1)
            heights = xy[inside] @ self.planes[i, :2] + self.planes[i, 2]
            points.update((int(x), int(y), round(float(z), 5))
                          for (x, y), z in zip(ij[inside], heights))
        return np.asarray(sorted(points), dtype=float).reshape(-1, 3) * [spacing, spacing, 1.0]

    def supports_segment(self, start, end, height_tolerance):
        """Verify continuous projected support, allowing the height of a small riser."""
        low, high = np.minimum(start, end), np.maximum(start, end)
        low[2] -= height_tolerance
        high[2] += height_tolerance
        matches = ((self.high >= low - 1e-7) & (self.low <= high + 1e-7)).all(axis=1)
        if not matches.any():
            return False
        normal, offset, plane = self.inward[matches], self.offset[matches], self.planes[matches]
        delta = end - start
        height = plane[:, :2] @ start[:2] + plane[:, 2] - start[2]
        change = plane[:, :2] @ delta[:2] - delta[2]
        # Each projected triangle contributes an interval satisfying its three
        # edges and two bounds on vertical error from the reference segment.
        lhs = np.column_stack((normal @ start[:2] + offset,
                               height_tolerance + height, height_tolerance - height)) + 1e-7
        rate = np.column_stack((normal @ delta[:2], change, -change))
        static = abs(rate) < 1e-10
        cuts = np.divide(-lhs, rate, out=np.zeros_like(lhs), where=~static)
        enters = np.maximum(0., np.where(rate > 1e-10, cuts, -np.inf).max(axis=1))
        exits = np.minimum(1., np.where(rate < -1e-10, cuts, np.inf).min(axis=1))
        good = (enters <= exits) & ~np.any(static & (lhs < 0), axis=1)
        return connected_support_intervals(enters[good], exits[good], height[good], change[good],
                                           height_tolerance)


def connected_support_intervals(enters, exits, heights, changes, max_step):
    epsilon = 1e-7
    starts = (enters <= epsilon) & (abs(heights) <= 1e-5)
    goals = (exits >= 1. - epsilon) & (abs(heights + changes) <= 1e-5)
    if np.any(starts & goals):
        return True
    arrival = np.where(starts, 0., np.inf)
    pending = [(0., int(i)) for i in np.flatnonzero(starts)]
    heapq.heapify(pending)
    while pending:
        travelled, current = heapq.heappop(pending)
        if travelled > arrival[current]:
            continue
        if goals[current]:
            return True
        # An overlap in projection only permits switching surfaces where the
        # actual vertical jump fits the configured step, independent of both
        # surfaces' errors relative to the interpolated route.
        offset = heights - heights[current]
        rate = changes - changes[current]
        fixed = abs(rate) < 1e-10
        lower = np.divide(-max_step - offset, rate, out=np.zeros_like(rate), where=~fixed)
        upper = np.divide(max_step - offset, rate, out=np.zeros_like(rate), where=~fixed)
        begin = np.maximum(np.maximum(travelled, enters),
                           np.where(fixed, -np.inf, np.minimum(lower, upper)))
        end = np.minimum(np.minimum(exits[current], exits),
                         np.where(fixed, np.inf, np.maximum(lower, upper)))
        reachable = (begin <= end + epsilon) & ~(fixed & (abs(offset) > max_step + epsilon))
        for other in np.flatnonzero(reachable & (begin + epsilon < arrival)):
            arrival[other] = begin[other]
            heapq.heappush(pending, (float(begin[other]), int(other)))
        # A reachable face may end only at the goal or at another reachable face.
    return False


class Obstacles:
    """Use AABBs to cull candidates before testing the swept convex Go2 envelope."""

    def __init__(self, objects, envelope=BodyEnvelope(), *, minimum_headroom_m=None):
        self.objects = objects
        self.envelope = envelope
        self.triangle_bounds = [(item["triangles"].min(1), item["triangles"].max(1))
                                for item in objects]
        self.low = np.array([item["low"] for item in objects])
        self.high = np.array([item["high"] for item in objects])
        self.extent = envelope.inflated_half_extent
        self.lower = [-self.extent[0], -self.extent[1], envelope.root_band_m[0] - self.extent[2]]
        roof = envelope.root_band_m[1] + self.extent[2]
        if minimum_headroom_m is not None:
            # A map may admit a low passage independently of the controller
            # envelope. Leave the lateral footprint and obstacle floor intact.
            if (isinstance(minimum_headroom_m, bool)
                    or not isinstance(minimum_headroom_m, (int, float, np.integer, np.floating))
                    or not math.isfinite(minimum_headroom_m)
                    or minimum_headroom_m <= self.lower[2] + HEADROOM_TOLERANCE_M):
                raise ValueError("Minimum headroom must be finite and above the swept lower face")
            roof = float(minimum_headroom_m) - HEADROOM_TOLERANCE_M
        self.upper = [self.extent[0], self.extent[1], roof]

    def clearance(self, start, end, extra_xy):
        lower = np.minimum(start, end) + self.lower - [extra_xy, extra_xy, 0.]
        upper = np.maximum(start, end) + self.upper + [extra_xy, extra_xy, 0.]
        free = np.ones(len(lower), dtype=bool)
        offsets = np.array(list(product(
            (self.lower[0] - extra_xy, self.upper[0] + extra_xy),
            (self.lower[1] - extra_xy, self.upper[1] + extra_xy),
            (self.lower[2], self.upper[2]),
        )))
        axis_planes = np.concatenate((np.eye(3), -np.eye(3)))
        for i in range(0, len(lower), 192):
            batch = slice(i, i + 192)
            lo, hi = lower[batch], upper[batch]
            pairs = (self.high[:, 0] >= lo[:, None, 0]) & (self.low[:, 0] <= hi[:, None, 0])
            for axis in (1, 2):
                pairs &= (self.high[:, axis] >= lo[:, None, axis])
                pairs &= (self.low[:, axis] <= hi[:, None, axis])
            for row in np.flatnonzero(pairs.any(axis=1)):
                index = i + row
                center = (lo[row] + hi[row]) / 2
                equations = np.column_stack((axis_planes, np.r_[-hi[row], lo[row]]))
                if not np.array_equal(start[index], end[index]):
                    swept = np.concatenate((start[index] + offsets, end[index] + offsets))
                    equations = ConvexHull(swept).equations
                for collider in np.flatnonzero(pairs[row]):
                    item = self.objects[collider]
                    low, high = self.triangle_bounds[collider]
                    relevant = ((high >= lo[row]) & (low <= hi[row])).all(axis=1)
                    if (any(clips_triangle(face, equations) for face in item["triangles"][relevant])
                            or item["closed"] and np.all(center >= item["low"]) and np.all(center <= item["high"])
                            and inside_closed_mesh(center, item["triangles"])):
                        free[index] = False
                        break
        return free


def make_graph(supports, obstacles, spacing, max_step, max_grade, *, support_boundary=None, edge_margin=0.):
    points = supports.rasterize(spacing)
    points = points[obstacles.clearance(points, points, MIN_TURN_SPACE_M)]
    if support_boundary is not None:
        points = points[support_boundary.clear_segments(points, points, edge_margin)]
    if not len(points):
        raise ValueError("No supported XYZ points fit the Go2 body envelope")
    buckets = defaultdict(list)
    grid = np.rint(points[:, :2] / spacing).astype(int)
    for i, position in enumerate(grid):
        buckets[tuple(position)].append(i)
    links = []
    for i, (x, y) in enumerate(grid):
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            horizontal = spacing * math.hypot(dx, dy)
            links.extend((i, j) for j in buckets.get((x + dx, y + dy), ())
                         if abs(points[i, 2] - points[j, 2]) <= max(max_step, horizontal * max_grade))
    edges = np.asarray(links, dtype=np.int64).reshape(-1, 2)
    start, end = points[edges[:, 0]], points[edges[:, 1]]
    edges = edges[obstacles.clearance(start, end, MIN_TURN_SPACE_M)]
    # Each edge has local support even when two unrelated floors overlap in XY.
    edges = np.asarray([edge for edge in edges
                        if supports.supports_segment(*points[edge], max_step)], dtype=np.int64).reshape(-1, 2)
    if support_boundary is not None:
        edges = edges[support_boundary.clear_segments(points[edges[:, 0]], points[edges[:, 1]], edge_margin)]
    if not len(edges):
        raise ValueError("No collision-free connections between supported XYZ points")
    return points, edges


def weighted_graph(points, edges, spacing, *, edge_factors=None):
    left, right = edges.T
    degree = np.bincount(edges.ravel(), minlength=len(points))
    # Prefer the middle of a walkway over hugging its free-space boundary.
    sparse = np.flatnonzero(degree < 8)
    clearance = cKDTree(points[sparse]).query(points)[0] if len(sparse) else np.full(len(points), spacing)
    distance = np.linalg.norm(points[left] - points[right], axis=1)
    penalty = .7 * np.exp(-np.minimum(clearance[left], clearance[right]) / (.9 * spacing))
    weights = distance * (1. + penalty)
    if edge_factors is not None:
        weights *= edge_factors
    return coo_matrix((np.tile(weights, 2),
                       (np.r_[left, right], np.r_[right, left])),
                      shape=(len(points), len(points))).tocsr(), clearance
