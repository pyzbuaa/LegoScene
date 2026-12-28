"""Local whole-body height targets for an ordered navigation trajectory.

The environment labels remain the source of support and headroom. A sampled
FK box upper-bounds the body over each tread its XY projection touches. This
is a conservative motion target, not an assertion of dynamic feasibility.
First-hit table volumes and their explicitly marked lower bounds are immutable.
"""

from copy import deepcopy

import numpy as np
import shapely as sh

from .io import seal

SCHEMA = "legoscene.navigation_corridor.motion.3d.v1"
TOP_MARGIN_M = 0.10
AIRBORNE_BOTTOM_MARGIN_M = 0.02
LEGACY_TOP_MARGIN_M = 0.02
EPS = 1.0e-6
_FIELDS = ("left_m", "right_m", "front_m", "rear_m", "above_m", "below_m")
_AIR = {"flight", "airborne", "jump_flight"}
_JUMP = _AIR | {"takeoff", "take_off", "landing", "jump_takeoff", "jump_landing", "jump"}
_PASSAGE = {"first_hit", "prior_lower_bound"}
_TABLE_ROWS = {"measured_clearance", "prior_lower_bound"}


def _uncertain(nav, phases, air, verified, progress, reach):
    """A support discontinuity alone never identifies a jump or a step."""
    evidenced = verified and air.any()
    jump_task = "jump" in nav["task"].lower()
    unknown = np.array([not evidenced and (jump_task or p in _JUMP) for p in phases])
    for event in nav.get("support_jumps", []):
        j = event["state_index"]
        if not 0 < j < len(phases):
            raise ValueError("Invalid support jump index")
        expected = "step_up" if event["delta_z_m"] > 0 else "step_down"
        nearby = phases[j - 1 : j + 1]
        if expected in nearby or (evidenced and air[j - 1 : j + 1].any()):
            continue
        lo = np.searchsorted(progress, progress[j - 1] - reach)
        hi = np.searchsorted(progress, progress[j] + reach, "right")
        unknown[lo:hi] = True
    return unknown


def _overlap(poly, center, u, v, radius):
    """Separating axes of a convex XY patch and all oriented FK boxes."""
    delta = np.roll(poly, -1, axis=0) - poly
    normals = np.array([delta[:, 1], -delta[:, 0]])
    normals /= np.linalg.norm(normals, axis=0)
    half = abs(u @ normals) * radius[:, :1] + abs(v @ normals) * radius[:, 1:]
    hits = (center @ normals - half <= (poly @ normals).max(axis=0) + EPS).all(axis=1)
    for axis, limit in ((u, radius[:, 0]), (v, radius[:, 1])):
        projections = axis @ poly.T - np.einsum("ij,ij->i", axis, center)[:, None]
        hits &= (projections.min(axis=1) <= limit + EPS) & (projections.max(axis=1) >= -limit - EPS)
    return hits


def _clip(cell, poly, plane, lower, upper, kind):
    """Intersect two parallel height planes with the original XY prism.

    Ordinary V2 and approach/exit cells have parallel floor and roof. Table
    cells can have nonparallel roofs and are excluded before calling this.
    """
    if not 0 <= lower < upper <= cell["height_m"] + EPS:
        raise ValueError("Invalid motion slab")
    floor = plane + [0.0, 0.0, lower]
    roof = plane + [0.0, 0.0, upper]
    low = poly @ plane[:2] + floor[2]
    high = poly @ plane[:2] + roof[2]
    vertices = np.vstack((np.c_[poly, low], np.c_[poly, high]))
    a, b = np.asarray(cell["A"], float), np.asarray(cell["b"], float)
    if (vertices @ a.T > b + EPS).any():
        raise ValueError("Motion slab exceeds its environment cell")
    # Replace just the top/bottom constraints, preserving all horizontal faces.
    positive, negative = a[:, 2] > EPS, a[:, 2] < -EPS
    if positive.sum() != 1 or negative.sum() != 1:
        raise ValueError("Expected an upright environment prism")
    b = b.copy()
    b[positive] = a[positive, 2] * roof[2]
    b[negative] = a[negative, 2] * floor[2]
    if (vertices @ a.T > b + EPS).any():
        raise ValueError("Nonparallel motion constraints")
    cell.update(
        environment_support_plane=plane.tolist(),
        environment_clearance_m=cell["height_m"],
        environment_ceiling_plane=(plane + [0.0, 0.0, cell["height_m"]]).tolist(),
        floor_plane=floor.tolist(),
        ceiling_plane=roof.tolist(),
        roof_plane=roof.tolist(),
        height_m=float(upper - lower),
        height_range_m=[float(upper - lower)] * 2,
        height_source=kind,
        has_support=kind != "airborne",
        vertices=vertices.tolist(),
        b=b.tolist(),
    )
    if kind == "airborne":
        # The original surface can lie far below a flight. It is not a contact.
        cell["support_plane"] = None
    if "floor_z_m" in cell:
        cell["floor_z_m"] = float(floor[2])


class _Sweep:
    def __init__(self, nav, rows, sizes, phases, verified, top_margin_m):
        self.top_margin_m = top_margin_m
        self.xyz = np.asarray([r["root_xyz_m"] for r in rows], float)
        self.progress = np.asarray([r["progress_m"] for r in rows], float)
        u = np.asarray([r["tangent_xy"] for r in rows], float)
        if (
            self.xyz.shape != (len(rows), 3)
            or u.shape != (len(rows), 2)
            or not all(np.isfinite(arr).all() for arr in (self.xyz, self.progress, u))
            or (np.diff(self.progress) < -EPS).any()
        ):
            raise ValueError("Invalid motion trajectory")
        # Match the horizontal frame used by FK when a recording is stationary.
        u[np.linalg.norm(u, axis=1) < EPS] = [1.0, 0.0]
        u /= np.linalg.norm(u, axis=1)[:, None]
        self.u, self.v = u, np.c_[-u[:, 1], u[:, 0]]
        left, right, front, rear, above, below = sizes.T
        self.radius = 0.5 * np.c_[front + rear, left + right]
        self.center = self.xyz[:, :2] + 0.5 * ((front - rear)[:, None] * u + (left - right)[:, None] * self.v)
        self.top = self.xyz[:, 2] + above
        self.bottom = self.xyz[:, 2] - below
        self.ground = np.array([r.get("support_z_m", np.nan) for r in rows], float)
        if np.isnan(self.ground).any():
            # Archived table training rows can lack the newer profile fields.
            by_id = {c["id"]: c for c in nav["cells"]}
            for i in np.flatnonzero(np.isnan(self.ground)):
                pos = [*self.xyz[i, :2], 1.0]
                self.ground[i] = max(
                    (np.dot(by_id[k]["support_plane"], pos) for k in rows[i]["containing_cell_ids"]),
                    default=np.nan,
                )
        self.covered = np.array([bool(r["covered"]) for r in rows])
        self.phases = phases
        self.air = np.array([p in _AIR for p in phases])
        params = nav["parameters"]
        radius = np.max(np.hypot(np.maximum(left, right), np.maximum(front, rear)))
        self.reach = (
            radius + params.get("extension_per_end_m", 0.08) + 2 * params.get("path_fit_error_m", 0.04)
        )
        self.local_rise = 2 * params.get("max_step_m", 0.06)
        self.uncertain = _uncertain(nav, phases, self.air, verified, self.progress, self.reach)
        self.verified_air = self.air & ~self.uncertain
        self.index = np.arange(len(rows))
        self.conflict = np.zeros(len(rows), dtype=bool)
        self.clearance_unknown = self.uncertain | ~self.covered
        self.low_patches = []

    def check_obstacles(self, lookup):
        """A front or rear overhang can meet a beam before the root does.

        Test only candidate violations. A lower, wider height tier is not
        a physical beam where a taller tier covers the same patch.
        """
        if not self.low_patches:
            return
        # Clipped windows may include only the lower tier of a side passage.
        # Query all original roofs on this same physical support, including
        # neighboring windows. Never borrow another visit's fitted FK height.
        surfaces = [c for c in lookup.values() if c.get("source") not in _PASSAGE]
        tree = sh.STRtree([sh.Polygon(c["footprint_xy_m"]) for c in surfaces])
        for key, states in self.low_patches:
            c = lookup[key]
            table = c.get("source") in _PASSAGE
            plane = np.array(c["support_plane"] if table else c["environment_support_plane"])
            roof = np.array(c["roof_plane"] if table else c["environment_ceiling_plane"])
            region = sh.Polygon(c["footprint_xy_m"])
            ids = [] if table else sorted(surfaces[j]["id"] for j in tree.query(region))
            higher = [
                lookup[k]
                for k in ids
                if k != key
                and lookup[k].get("source") not in _PASSAGE
                and lookup[k]["environment_clearance_m"] > c["environment_clearance_m"] + EPS
                and np.max(abs(plane - lookup[k]["environment_support_plane"])) < EPS
            ]
            # A parallel ceiling has a constant offset above the support.
            # Remove overlapping taller tiers before testing the remaining
            # patch. Each taller tier is checked independently in turn.
            if higher:
                region = region.difference(sh.union_all([sh.Polygon(a["footprint_xy_m"]) for a in higher]))
            if region.is_empty:
                continue
            along = self.u[states] * self.radius[states, :1]
            side = self.v[states] * self.radius[states, 1:]
            bodies = sh.polygons(
                self.center[states, None, :]
                + np.stack([-along - side, along - side, along + side, -along + side], axis=1)
            )
            overlaps = sh.intersection(bodies, region)
            touched = sh.area(overlaps) > 1e-10
            if not touched.any():
                continue
            idx = states[touched]
            xy, owner = sh.get_coordinates(overlaps[touched], return_index=True)
            level = xy @ plane[:2] + plane[2]
            high = xy @ roof[:2] + roof[2]
            under = self.verified_air[idx[owner]] & (self.bottom[idx[owner]] < level - EPS)
            above = self.top[idx[owner]] > high + EPS
            self.conflict[idx[owner[under]]] = True
            # A lower bound or an artificial survey cap cannot establish
            # an overhead obstruction on its own.
            bounded = c.get("source") != "prior_lower_bound" and c.get("ceiling_limited", True)
            target = self.conflict if bounded else self.clearance_unknown
            target[idx[owner[above]]] = True

    def fit(self, cell, bounds):
        table = cell.get("source") in _PASSAGE
        poly = np.asarray(cell["footprint_xy_m"], float)
        plane = np.asarray(cell["support_plane"], float)
        if plane.shape != (3,) or len(poly) < 3 or cell["height_m"] <= 0:
            raise ValueError("Invalid support geometry")
        start, stop = bounds
        # Local progress prevents repeated visits to the same XY location from
        # contaminating one another. A support test separates stacked floors
        # and adjacent flights, while letting one body span several treads.
        lo = np.searchsorted(self.progress, self.progress[start] - self.reach)
        hi = np.searchsorted(self.progress, self.progress[stop - 1] + self.reach, "right")
        sl = slice(lo, hi)
        indices = self.index[sl]
        same = (indices >= start) & (indices < stop)
        near = np.abs(self.ground[sl] - (self.xyz[sl, :2] @ plane[:2] + plane[2])) <= self.local_rise + EPS
        hit = _overlap(poly, self.center[sl], self.u[sl], self.v[sl], self.radius[sl])
        local = hit & self.covered[sl]
        use = local & (same | (near & ~self.uncertain[sl] & ~self.air[sl]))
        # In a flight-only window, exclude nearby stance poses entirely.
        is_air = bool(self.verified_air[start:stop].all())
        if is_air:
            use = local & same
        occupied = indices[use]
        if not len(occupied):
            # Lateral patches can lie outside every sampled body footprint.
            # Keep them local without promoting them to verified observations.
            occupied = self.index[start:stop]
            kind = "unobserved_lateral"
        elif is_air:
            kind = "airborne"
        else:
            kind = "body_sweep"
        base = poly @ plane[:2] + plane[2]
        lowest = cell["height_range_m"][0] if table else cell["height_m"]
        conflicts = use & (
            (self.top[sl] > base.min() + lowest + EPS)
            | (self.verified_air[sl] & (self.bottom[sl] < base.max() - EPS))
        )
        if conflicts.any():
            self.low_patches.append((cell["id"], indices[conflicts]))
        if table:
            # The physical roof is an independent target even if the recorded
            # whole-body box projects into a lower beam at one of its corners.
            return
        # For ramps, taking the lowest support anywhere on the clipped patch
        # bounds even a horizontal body spanning a grade change.
        top = self.top[occupied].max() + self.top_margin_m - base.min()
        lower = 0.0
        if is_air:
            lower = max(0.0, float(self.bottom[occupied].min() - AIRBORNE_BOTTOM_MARGIN_M - base.max()))
        upper = min(float(cell["height_m"]), float(top))
        if upper <= lower + EPS:
            # Never extrapolate outside the original free cell when evidence
            # is missing on another layer.
            lower, upper, kind = 0.0, cell["height_m"], "unobserved_lateral"
        _clip(cell, poly, plane, lower, upper, kind)


def _label(row, i, sweep, lookup):
    # This indicates a possible vertical envelope conflict, not a physics
    # contact or a guarantee of full lateral, foot or dynamic clearance.
    unknown = sweep.clearance_unknown[i] or row.get("height_status") == "prior_lower_bound"
    row["body_clearance_conflict"] = True if sweep.conflict[i] else None if unknown else False
    if row.get("height_status") in _TABLE_ROWS:
        row["environment_clearance_m"] = row["height_m"]
        return
    xyz = sweep.xyz[i]
    pos = [*xyz[:2], 1.0]
    members = [lookup[k] for k in row["containing_cell_ids"]]
    active = [c for c in members if c.get("source") not in _PASSAGE]
    if not active or not row["covered"]:
        row.update(
            height_m=None,
            height_mask=False,
            height_status="uncovered",
            floor_z_m=None,
            ceiling_z_m=None,
            environment_clearance_m=None,
            height_cell_ids=[],
        )
        return
    # When ceilings are represented in tiers, choose the tallest opening
    # actually containing this point on the highest support below it.
    floors = [np.dot(c["environment_support_plane"], pos) for c in active]
    ground = max(floors)
    options = [c for z, c in zip(floors, active, strict=True) if z >= ground - EPS]
    picked = max(options, key=lambda c: (np.dot(c["ceiling_plane"], pos), c["environment_clearance_m"]))
    ceiling = float(np.dot(picked["ceiling_plane"], pos))
    floor = float(np.dot(picked["floor_plane"], pos))
    clearance = max(c["environment_clearance_m"] for c in options)
    status = "body_sweep"
    valid = True
    if sweep.uncertain[i]:
        status, valid = "unverified_transition", False
    elif sweep.verified_air[i]:
        # A single original XY window can contain takeoff, flight and landing.
        # Tighten each airborne interval in time without changing segment IDs.
        floor = max(floor, float(sweep.bottom[i] - AIRBORNE_BOTTOM_MARGIN_M))
        ceiling = min(ceiling, float(sweep.top[i] + sweep.top_margin_m))
        status = "airborne"
    elif sweep.phases[i] in ("step_up", "step_down"):
        status = sweep.phases[i]
    if valid and sweep.clearance_unknown[i] and not sweep.conflict[i]:
        status, valid = "unverified_clearance", False
    if valid and (
        sweep.conflict[i] or sweep.top[i] > ceiling + EPS or (sweep.air[i] and sweep.bottom[i] < floor - EPS)
    ):
        status, valid = "obstacle_conflict", False
    row.update(
        floor_z_m=floor,
        ceiling_z_m=ceiling,
        height_m=ceiling - floor,
        height_mask=valid,
        height_status=status,
        environment_clearance_m=clearance,
        height_cell_ids=[picked["id"]],
        has_support=not bool(sweep.air[i]),
    )


def apply_motion_height(nav, rows, envelopes, phases, *, aerial_verified=False, top_margin_m=TOP_MARGIN_M):
    """Fit a new sealed training stream. Never modify the environment or original labels."""
    n = len(rows)
    if (
        not n
        or nav["state_count"] != n
        or len(phases) != n
        or len(envelopes) != n
        or any(p is not None and not isinstance(p, str) for p in phases)
    ):
        raise ValueError("Invalid motion input lengths or phases")
    sizes = np.array([[r[k] for k in _FIELDS] for r in envelopes], float)
    if not np.isfinite(sizes).all() or (sizes <= 0.0).any():
        raise ValueError("Invalid FK envelope")
    if type(top_margin_m) not in (float, int) or not np.isfinite(top_margin_m) or top_margin_m < 0:
        raise ValueError("Invalid top margin")
    sweep = _Sweep(
        nav,
        rows,
        sizes,
        [p.lower() if p else None for p in phases],
        aerial_verified is True,
        float(top_margin_m),
    )
    new = deepcopy(nav)
    new["source_navigation_identity"] = new.pop("identity")
    new.update(
        schema_version=SCHEMA,
        motion_height={
            "tracking_room_m": float(top_margin_m),
            "aerial_verified": bool(sweep.verified_air.any()),
            "model": "sampled_whole_body_box",
        },
    )
    # Replaying v1 must reproduce its original serialized geometry and identity.
    if top_margin_m != LEGACY_TOP_MARGIN_M:
        new["motion_height"]["airborne_bottom_margin_m"] = AIRBORNE_BOTTOM_MARGIN_M
    segments = new["segments"]
    for c in new["cells"]:
        sweep.fit(c, segments[c["segment_index"]]["state_range"])
    lookup = {c["id"]: c for c in new["cells"]}
    sweep.check_obstacles(lookup)
    states = deepcopy(rows)
    for i, row in enumerate(states):
        if row["state_index"] != i:
            raise ValueError("Misaligned state indices")
        _label(row, i, sweep, lookup)
    return seal(new), states
