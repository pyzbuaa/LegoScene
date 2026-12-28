"""Depth-tested, seam-free training-corridor preview for recorded RGB-D frames.

All operations are on display geometry. Do not use projected masks as labels.
The amber guide follows the recorded root projected close to its support.
An arc-length Gaussian (sigma 7 cm, maximum displacement 2.5 cm) suppresses
gait jitter for display only. Keep corners and require each smoothing strip
to stay in the local footprint. Depth zero denotes no return, as in Isaac.
Depth is metric distance to the optical image plane, not range along a ray.
"""
from collections import defaultdict
from functools import lru_cache

import cv2 as cv
import numpy as np
import shapely as sh


def _camera(row):
    pose = row["camera_pose"]
    pos = np.asarray(pose["position_m"], float)
    q = np.asarray(pose["orientation_wxyz"], float)
    k = np.asarray(row["camera_intrinsics"], float)
    if (pos.shape != (3,) or q.shape != (4,) or k.shape != (3, 3)
            or not np.isfinite(np.r_[pos, q, k.ravel()]).all() or abs(np.linalg.norm(q)-1) > .001
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], (0, 0, 1))):
        raise ValueError("Invalid RGB camera pose or calibration")
    w, x, y, z = q / np.linalg.norm(q)
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return pos, r @ k.T


def _covered_rims(groups, polys, roofs):
    """For each level landing, only the tallest panel owns a shared rim."""
    masks = {}
    for indices in groups:
        covered = None
        for j in sorted(indices, key=lambda i: -roofs[i][0, 2]):
            if covered is not None:
                masks[j] = covered.buffer(1.e-7)
            covered = polys[j] if covered is None else covered.union(polys[j])
    return masks


def _shell(cells, landing_groups=()):
    """Return cap polygons, exposed side panels and their longitudinal rails.

    Use a planar union only to *select* exposed wall edges. Each cap and each
    wall endpoint retains its own original 3D coordinates. This preserves real
    tread elevations, sloped ceilings and holes such as table legs.
    """
    floors, roofs = zip(*(np.split(v, 2) for v in cells))
    polys = [sh.Polygon(f[:, :2]) for f in floors]
    # Remove sub-millimetre cracks due to independent cutting of neighbours.
    outline = sh.union_all(polys).buffer(.0001, join_style="mitre").buffer(-.0001, join_style="mitre")
    band = outline.boundary.buffer(.0002, join_style="mitre")
    sides, rails = [], []
    hidden = _covered_rims(landing_groups, polys, roofs)
    for j, (base, top, poly) in enumerate(zip(floors, roofs, polys)):
        if not band.intersects(poly.exterior):
            continue
        for i in range(len(base)):
            p, q = base[i-1], base[i]
            delta = q[:2] - p[:2]
            norm2 = delta @ delta
            if norm2 < 1.e-8:
                continue
            line = sh.LineString([p[:2], q[:2]]).intersection(band)
            if j in hidden:
                line = line.difference(hidden[j])
            for part in sh.get_parts(line):
                if part.length < .001:
                    continue
                xy = np.array(part.coords)[[0, -1]]
                t = ((xy - p[:2]) @ delta / norm2)[:, None]
                low = p + t*(q-p)
                high = top[i-1] + t*(top[i]-top[i-1])
                sides.append(np.vstack([low, high[::-1]]))
                rails.extend([low, high])
    # Close only real step discontinuities on a shared edge. No convex hulls
    # and no bridges between separated or overlapping floors.
    levels = defaultdict(list)
    for poly, base in zip(polys, floors):
        if np.ptp(base[:, 2]) < 1.e-5:
            levels[round(base[0, 2], 5)].append(poly)
    risers = []
    levels = [(z, sh.union_all(ps, grid_size=1.e-5)) for z, ps in sorted(levels.items())]
    for (z0, p), (z1, q) in zip(levels, levels[1:]):
        if not .01 < z1-z0 < .25:
            continue
        for part in sh.get_parts(p.boundary.intersection(q.boundary)):
            if part.length <= .001:
                continue
            pts = np.asarray(part.coords)
            for a, b in zip(pts, pts[1:]):
                risers.append(np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]]))
    # Adjacent cells may change elevation along an exposed rail. Connect
    # coincident ends vertically but never connect a physical gap.
    joins = defaultdict(list)
    for n, edge in enumerate(rails):
        for a in edge:
            joins[(n % 2, *np.rint(a[:2] * 2500))].append(a)
    for points in joins.values():
        points.sort(key=lambda p: p[2])
        for a, b in zip(points, points[1:]):
            if .002 < b[2]-a[2] < .25:
                rails.append(np.stack([a, b]))
    return ((*floors, *risers), roofs, sides), np.asarray(rails).reshape(-1, 2, 3)


def _face(mask, poly, inv_depth):
    """Fill one projected cap/wall, with perspective-correct depth per pixel."""
    near = .085
    keep = poly[:, 2] >= near
    if not keep.any():
        return
    if not keep.all():
        out = []
        for i, b in enumerate(poly):
            a = poly[i-1]
            if keep[i-1] != keep[i]:
                out.append(a + (b-a)*((near-a[2])/(b[2]-a[2])))
            if keep[i]:
                out.append(b)
        poly = np.array(out)
    uv = poly[:, :2]/poly[:, 2:]
    x, y, w, h = cv.boundingRect(uv.astype(np.float32))
    right, bottom = min(x+w, mask.shape[1]), min(y+h, mask.shape[0])
    x, y = max(0, x), max(0, y)
    if x >= right or y >= bottom:
        return
    # The plane in homogeneous pixels satisfies a*u + b*v + c = 1/Z.
    normal = np.cross(poly[1]-poly[0], poly[-1]-poly[0])
    d = normal @ poly[0]
    if abs(d) < 1.e-10:
        return
    a, b, c = normal/d
    patch = np.zeros((bottom-y, right-x), np.uint8)
    cv.fillConvexPoly(patch, np.rint((uv - [x, y])*16).astype(np.int32), 255, shift=4)
    iz = a*np.arange(x, right, dtype=np.float32) + (b*np.arange(y, bottom, dtype=np.float32) + c)[:, None]
    patch[iz < inv_depth[y:bottom, x:right]] = 0
    dst = mask[y:bottom, x:right]
    cv.max(dst, patch, dst)


def _segments(mask, edges, inv_depth, width):
    """Frustum clip and split lines against measured occluders."""
    if not len(edges):
        return
    h, w = inv_depth.shape
    scale = mask.shape[0] // h
    u, v, z = edges.transpose(2, 0, 1)
    f = np.stack([z-.085, u, v, (w-1)*z-u, (h-1)*z-v], axis=2)
    a, b = f[:, 0], f[:, 1]
    good = ~np.any((a < 0) & (b < 0), axis=1)
    t = np.divide(a, a-b, where=(a < 0) != (b < 0), out=np.zeros_like(a))
    start = np.where(a < 0, t, 0).max(axis=1)
    end = np.where(b < 0, t, 1).min(axis=1)
    good &= end >= start
    ts = np.stack([start[good], end[good]], axis=1)[:, :, None]
    q = edges[good, :1] + ts*(edges[good, 1:] - edges[good, :1])
    q[..., 2] = 1/q[..., 2]
    q[..., :2] *= q[..., 2:]
    q[..., 0] = q[..., 0].clip(0, w-1)
    q[..., 1] = q[..., 1].clip(0, h-1)
    for p, r in q:
        count = 2 + int(np.max(np.abs(p[:2]-r[:2])))
        pts = p + (r-p)*np.linspace(0, 1, count)[:, None]
        xy = np.rint((pts[:, :2]*scale + .5*(scale-1))*16).astype(np.int32)
        values = cv.remap(inv_depth, pts[:, None, :2].astype(np.float32), None, cv.INTER_LINEAR,
                          borderMode=cv.BORDER_REPLICATE)
        on = pts[:, 2] >= values[:, 0]
        cuts = np.flatnonzero(np.diff(np.r_[False, on, False].astype(np.int8))).reshape(-1, 2)
        for i, j in cuts:
            if j-i >= 2:
                cv.line(mask, tuple(xy[i]), tuple(xy[j-1]), 255, width*scale, cv.LINE_AA, shift=4)


def _tint(image, mask, color, weight):
    if not cv.countNonZero(mask):
        return
    # cv.multiply avoids large float64 intermediates for compositing.
    alpha = cv.cvtColor(mask, cv.COLOR_GRAY2RGB)
    delta = cv.subtract(np.asarray(color + (0,), dtype=np.float64), image, dtype=cv.CV_32F)
    cv.multiply(delta, alpha, delta, scale=weight/255., dtype=cv.CV_32F)
    cv.add(image, delta, image, dtype=cv.CV_8U)


class CorridorOverlay:
    """One immutable annotation sequence. Supply the original aligned raw row per frame."""

    def __init__(self, nav, targets, preview_m=3.2):
        if not targets or not np.isfinite(preview_m) or preview_m <= 0:
            raise ValueError("Require a non-empty recorded trajectory and positive lookahead")
        self._cells = {c["id"]: np.asarray(c["vertices"], float) for c in nav["cells"]}
        self._segments = nav["segments"]
        self._turns = [tuple(t["segment_range"]) for t in nav.get("landing_turns", [])]
        self._segment = np.array([r["segment_index"] for r in targets])
        self._progress = np.array([r["progress_m"] for r in targets])
        self._end = np.array([s["progress_range_m"][1] for s in self._segments])
        if (not np.isfinite(self._progress).all() or self._progress[0] < 0
                or np.any(np.diff(self._progress) < 0) or self._segment.min() < 0
                or self._segment.max() >= len(self._segments)):
            raise ValueError("Targets must follow the time-ordered training corridor")
        self._preview = preview_m
        self._shell = lru_cache(maxsize=6)(self._window)
        # Anchor arrows in world coordinates so they don't slide along the floor.
        track = np.array([r["root_xyz_m"] for r in targets], float)
        for p, r in zip(track, targets):
            z = r.get("support_z_m")
            if not r["covered"] or z is None:
                p[:] = np.nan
            else:
                p[2] = z+.027
        # Keep small support discontinuities and remove sub-pixel gait vibration.
        self._s = np.unique(np.r_[np.arange(0, self._progress[-1], .024), self._progress[-1]])
        self._path = np.stack([np.interp(self._s, self._progress, a) for a in track.T], axis=1)
        self._links = self._smooth_guide(track)
        self._arrows = np.arange(.41, self._s[-1]-.05, .62)

    def _smooth_guide(self, track):
        """Constrain display-only smoothing to the actual local corridor."""
        xy = self._path[:, :2]
        kernel = np.exp(-.5*(np.arange(-8, 9)*.024/.07)**2)
        kernel /= kernel.sum()
        padded = np.pad(xy, ((8, 8), (0, 0)), mode="edge")
        candidate = np.stack([np.convolve(x, kernel, "valid") for x in padded.T], axis=1)
        left, right = xy-padded[3:-13], padded[13:-3]-xy
        # Retain sharp turns (>40 degrees), endpoints and discontinuities.
        keep = (np.sum(left*right, axis=1) < .766*np.linalg.norm(left, axis=1)*np.linalg.norm(right, axis=1))
        keep |= ~np.isfinite(candidate).all(axis=1) | (np.linalg.norm(candidate-xy, axis=1) > .025)
        keep[[0,-1]] = True
        candidate[keep] = xy[keep]
        links = np.isfinite(xy[:-1]).all(axis=1) & np.isfinite(xy[1:]).all(axis=1)
        if len(xy) < 2:
            return links
        # A zero-length pause or an uncovered frame can disappear in arc-length
        # resampling. Never connect the two sides of a recording gap.
        gaps = np.flatnonzero(~np.isfinite(track).all(axis=1))
        if len(gaps):
            i = self._s.searchsorted(self._progress[gaps])
            links[np.clip(np.r_[i-1, i], 0, len(links)-1)] = False
        group = self._segment[self._progress.searchsorted(self._s, side="left")]
        pairs = np.stack([group[:-1], group[1:]], axis=1)
        for a, b in np.unique(pairs[links], axis=0):
            ids = np.flatnonzero(links & (group[:-1] == a) & (group[1:] == b))
            vertices = (self._cells[k] for seg in self._segments[a:b+1] for k in seg["cell_ids"])
            faces = [sh.Polygon(v[:len(v)//2, :2]) for v in vertices]
            region = sh.union_all(faces).buffer(1.e-6)
            # Convex hulls here are conservative containment tests only. They
            # cannot add floor space or change the training corridor.
            strip = np.stack([xy[ids], xy[ids+1], candidate[ids], candidate[ids+1]], axis=1)
            failed = ids[~sh.covers(region, sh.convex_hull(sh.multipoints(strip)))]
            if len(failed):
                candidate[failed] = xy[failed]
                candidate[failed+1] = xy[failed+1]
                actual = sh.linestrings(np.stack([xy[failed], xy[failed+1]], axis=1))
                links[failed] = sh.covers(region, actual)
        xy[:] = candidate
        return links

    def _window(self, first, stop):
        cells, groups = [], defaultdict(list)
        for j in range(first, stop):
            for k in self._segments[j]["cell_ids"]:
                for start, end in self._turns:
                    if start <= j < end:
                        groups[start].append(len(cells))
                cells.append(self._cells[k])
        return _shell(cells, groups.values()) if cells else (([], [], []), np.empty((0, 2, 3)))

    def _visible_range(self, first, progress):
        """Keep a stable landing outline and hide the return flight on approach."""
        limit = progress + self._preview
        stop = min(len(self._segments), self._end.searchsorted(limit)+1)
        for entry, exit_index in self._turns:
            if first < entry:
                stop = min(stop, exit_index)
                limit = min(limit, self._end[exit_index-1])
                break
            if first < exit_index:
                first = entry
        return first, stop, limit

    def render(self, rgb, depth, row):
        """Return a new RGB uint8 image, preserving the unannotated recording."""
        if depth.ndim != 2 or rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3):
            raise ValueError("Expected H×W×3 RGB and a matching H×W optical depth map")
        pos, proj = _camera(row)
        index = row["index"]
        if not 0 <= index < len(self._progress):
            raise ValueError("Frame index is outside the recorded trajectory")
        progress = self._progress[index]
        first, stop, limit = self._visible_range(self._segment[index], progress)
        faces, rails = self._shell(first, stop)
        depth = np.asarray(depth, np.float32)
        inv = np.divide(1., depth*1.003+.02, where=depth>.001, out=np.zeros_like(depth))
        masks = np.zeros((3, *depth.shape), np.uint8)
        for polygons, mask in zip(faces, masks):
            for poly in polygons:
                _face(mask, (poly-pos) @ proj, inv)
        ground, roof, sides = masks
        sides[(ground > 0) | (roof > 0)] = 0
        out = rgb.copy()
        for cap, color, weight in [(sides, (15, 169, 167), .14), (roof, (39, 177, 181), .08),
                                   (ground, (3, 169, 156), .28)]:
            _tint(out, cv.GaussianBlur(cap, (3, 3), .7), color, weight)
        rim = np.zeros_like(ground)
        _segments(rim, (rails-pos) @ proj, inv, 1)
        _tint(out, cv.dilate(rim, np.ones((3, 3), np.uint8)), (0, 71, 77), .58)
        _tint(out, rim, (65, 238, 210), .96)
        lo, hi = self._s.searchsorted([progress, limit])
        path = (self._path[lo:hi]-pos) @ proj
        edges = np.stack([path[:-1], path[1:]], axis=1)
        # Supersample the guide to keep oblique paths smooth in motion.
        arrow = np.zeros((2*depth.shape[0], 2*depth.shape[1]), np.uint8)
        _segments(arrow, edges[self._links[lo:hi-1]], inv, 2)
        anchors = []
        for s in self._arrows[(self._arrows>progress+.08) & (self._arrows<limit-.08)]:
            idx = self._s.searchsorted([s-.07, s, s+.05])
            if not self._links[idx[0]:idx[-1]].all():
                continue
            pts = (self._path[idx]-pos) @ proj
            if not np.isfinite(pts).all() or np.min(pts[:, 2]) < .15:
                continue
            a, b, c = pts[:, :2]/pts[:, 2:]
            direction = c-a
            dist = np.linalg.norm(direction)
            if dist < 2:
                continue
            if any(np.linalg.norm(b-p) < 34 for p in anchors):
                continue
            if not (6 < b[0] < rgb.shape[1]-6 and 6 < b[1] < rgb.shape[0]-6):
                continue
            if not ground[tuple(np.rint(b[::-1]).astype(int))]:
                continue
            anchors.append(b)
            size = np.clip(16/pts[1, 2], 8, 17)
            u = direction * (size/dist)
            n = np.array([-u[1], u[0]])*.59
            tips = np.rint((np.array([b-u*.6-n, b+u*.36, b-u*.6+n])*2+.5)*16).astype(np.int32)
            cv.polylines(arrow, [tips], False, 255, 6, cv.LINE_AA, shift=4)
        arrow = cv.resize(arrow, ground.shape[::-1], interpolation=cv.INTER_AREA)
        arrow[cv.dilate(ground, np.ones((3, 3), np.uint8)) == 0] = 0
        _tint(out, cv.dilate(arrow, np.ones((3, 3), np.uint8)), (111, 52, 8), .78)
        _tint(out, arrow, (255, 177, 52), 1.)
        return out
