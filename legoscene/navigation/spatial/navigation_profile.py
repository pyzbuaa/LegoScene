"""Geometry and terrain profiles for labels. Never used to command the robot."""
import numpy as np

from .environment import EPS

# Horizontal metres. A narrow opening can have unequal left/right extents.
NARROW_M = 2.0
LEVEL_M = .015
LOW_OVERHEAD_M = .60
TREAD_RUN_M = .75
OPEN_HALF_M = .35
WIDE_PASSAGE_HALF_M = 1.


def _terrain(ground, rise, clearance, valid, progress, max_step, task):
    """Classify horizontal tread runs, rather than individual fit windows."""
    kinds = np.full(len(ground), "flat", dtype=object)
    kinds[rise > .05] = "stairs"
    dz = np.diff(ground)
    paired = valid[1:] & valid[:-1]
    breaks = np.flatnonzero((abs(dz) > LEVEL_M) | ~paired) + 1
    jumps = []
    for i in breaks:
        if paired[i-1] and abs(dz[i-1]) > max_step + EPS:
            # Height discontinuities in recorded supports are geometric
            # observations. Do not certify the transition or insert a ramp.
            jumps.append(dict(state_index=int(i), delta_z_m=round(float(dz[i-1]), 8)))
    limits = [0, *breaks, len(ground)]
    for a, b in zip(limits, limits[1:]):
        if not valid[a] or progress[b-1]-progress[a] > TREAD_RUN_M:
            continue
        changes = [dz[i-1] for i in (a, b) if 0 < i < len(ground) and paired[i-1]]
        if changes and max(map(abs, changes)) <= max_step + EPS:
            kinds[a:b] = "stairs"
    # Use actual local clearance, not the episode name, for approach/exit.
    low = valid & (clearance <= LOW_OVERHEAD_M)
    kinds[low] = "under_table" if task == "under_table" else "low_clearance"
    kinds[~valid] = "uncovered"
    return kinds, jumps


class Profile:
    """Lateral sections through measured roots on the same supporting layer."""

    def __init__(self, env, rows, xyz, progress, task):
        cells = sorted(env["cells"], key=lambda c: c["id"])
        self.cells = cells
        self.xyz = xyz
        by_name = {c["id"]: i for i, c in enumerate(cells)}
        self.planes = np.array([c["support_plane"] for c in cells], float).reshape(-1, 3)
        self.height = np.array([c["height_m"] for c in cells])
        self.A = np.array([c["A"][:4] for c in cells]).reshape(-1, 4, 3)[:, :, :2]
        self.b = np.array([c["b"][:4] for c in cells]).reshape(-1, 4)
        self.seed = np.full(len(rows), -1, dtype=int)
        ground = np.zeros(len(rows))
        grade = np.zeros(len(rows))
        self.fields = [{} for _ in rows]
        clearance = np.zeros(len(rows))
        for k, row in enumerate(rows):
            if not row["covered"]:
                continue
            ids = [by_name[s] for s in row["containing_cell_ids"]]
            if not ids:
                raise ValueError("Missing support for a covered state")
            x, y, _ = xyz[k]
            # Select the highest actual support below the body at this XY.
            # Overlapping tiers on that support give several valid clearances.
            levels = self.planes[ids] @ [x, y, 1.]
            floor = max(levels)
            index = max((j for j, z in zip(ids, levels) if z >= floor-EPS),
                        key=lambda j: (self.height[j], -j))
            self.seed[k] = index
            ground[k] = self.planes[index] @ [x, y, 1.]
            grade[k] = np.linalg.norm(self.planes[index, :2])
            clearance[k] = self.height[index]
            self.fields[k] = dict(support_z_m=round(ground[k].item(), 8),
                                  ceiling_z_m=round(float(ground[k]+clearance[k]), 8),
                                  ceiling_limited=cells[index]["ceiling_limited"],
                                  environment_cell_id=cells[index]["id"])
        self.max_step = float(env.get("max_step_m", .06))
        self.kinds, self.jumps = _terrain(ground, grade, clearance, self.seed >= 0,
                                         progress, self.max_step, task)

    def _sections(self, first, stop, normal):
        """Intersect each ray with coplanar footprints at measured body height.

        Merge touching intervals only in the component containing offset zero.
        Keep each contributing height tier separate when clipping the 3-D cells.
        """
        result = [None] * (stop-first)
        seeds = self.seed[first:stop]
        for seed in np.unique(seeds[seeds >= 0]):
            plane = self.planes[seed]
            ids = np.flatnonzero(np.max(abs(self.planes-plane), axis=1) <= EPS)
            loc = np.flatnonzero(seeds == seed)
            pts = self.xyz[first+loc]
            xy = pts[:, :2]
            z = pts[:, 2] - xy @ plane[:2] - plane[2]
            A = self.A[ids]
            # A (p + t * normal) <= b, with t positive to the left.
            slope = A @ normal
            delta = self.b[ids] - np.einsum("cij,kj->kci", A, xy)
            # A measured root on a tread boundary can have a sub-micrometre
            # negative slack. Dividing that residual by a grazing slope can
            # move the seed interval off the origin. Clamp in face space only
            # on the verified seed. Do not enlarge or connect adjacent cells.
            anchored = (ids == seed)[None, :] & (delta >= -EPS).all(axis=2)
            delta[anchored] = np.maximum(delta[anchored], 0.)
            parallel = abs(slope) < 1.e-10
            t = delta / np.where(parallel, 1., slope)
            lo = np.max(np.where(slope < -1.e-10, t, -np.inf), axis=2)
            hi = np.min(np.where(slope > 1.e-10, t, np.inf), axis=2)
            ok = ((hi >= lo-EPS) & ~np.any(parallel & (delta < -EPS), axis=2)
                  & (self.height[ids] >= z[:, None]-EPS))
            for k, j in enumerate(loc):
                intervals = sorted((lo[k,c], hi[k,c], self.cells[ids[c]]["id"])
                                   for c in np.flatnonzero(ok[k]))
                start, end, names = self._connected(intervals)
                result[j] = (start, end, names)
        return result

    @staticmethod
    def _connected(intervals):
        group = set()
        start = end = -np.inf
        for a, b, name in intervals:
            if a > end + EPS:
                if start <= EPS and end >= -EPS:
                    break
                start, group = a, set()
                end = b
            end = max(end, b)
            group.add(name)
        if not group or start > EPS or end < -EPS:
            raise ValueError("No connected section at a covered state")
        return min(0., start), max(0., end), group

    def split(self, first, stop, a, b, center, direction, progress):
        normal = np.array([-direction[1], direction[0]])
        sections = self._sections(first, stop, normal)
        offsets = (self.xyz[first:stop, :2] - center) @ normal
        regimes = []
        for index, section in enumerate(sections, first):
            tight = False
            if section is not None:
                lo, hi, _ = section
                tight = hi-lo <= NARROW_M+EPS
                self.fields[index].update(left_clearance_m=round(float(hi), 8),
                                          right_clearance_m=round(float(-lo), 8))
            regimes.append((self.kinds[index], tight))
        cuts = [first]
        steps = {event["state_index"] for event in self.jumps}
        for i in range(first+1, stop):
            if i in steps or regimes[i-first] != regimes[i-first-1]:
                cuts.append(i)
        cuts.append(stop)
        edges = [a, *[.5*(progress[j-1]+progress[j]) for j in cuts[1:-1]], b]
        for l, r, u, v in zip(cuts, cuts[1:], edges, edges[1:]):
            kind, tight = regimes[l-first]
            origin = center + .5*(u+v-a-b)*direction
            ids = set()
            radius = WIDE_PASSAGE_HALF_M if kind in ("stairs", "under_table", "low_clearance") else OPEN_HALF_M
            left = right = 0. if tight else radius
            for j in range(l-first, r-first):
                if sections[j] is None:
                    continue
                lo, hi, names = sections[j]
                ids.update(names)
                if tight:
                    left = max(left, offsets[j]+hi)
                    right = max(right, -offsets[j]-lo)
            # Retain the measured path as the reference axis. Only the
            # clipping box shifts for an asymmetric bottleneck.
            props = dict(width_mode="opening" if tight else "local",
                         left_extent_m=round(float(left), 8), right_extent_m=round(float(right), 8))
            yield l, r, u, v, origin, direction, ids, kind, .5*(left+right), props

    def describe(self):
        return dict(max_opening_m=NARROW_M, low_overhead_m=LOW_OVERHEAD_M,
                    tread_run_m=TREAD_RUN_M, level_tolerance_m=LEVEL_M, max_step_m=self.max_step)
