"""Smooth the lateral outline of the measured training corridor only.

Adjacent directed windows meet at the same world-space cross section. Intersect
each envelope with each existing convex piece separately, never with a hull of
the environment. This keeps table legs, holes, tread heights and ceiling cuts.
"""
import numpy as np
from shapely.geometry import MultiPoint

from .io import seal
from .training_sections import EPS, refresh_sections
from .training_width import _clip, _frame

SIDE_RATE = 0.50
BLEND_M = 0.38
SEAM_M = 0.001


def _limits(x, cap):
    """Largest slope-limited minorant, then remove local peaks at metric scale."""
    w = np.minimum.accumulate(cap - SIDE_RATE*x[:, None], axis=0) + SIDE_RATE*x[:, None]
    w = np.minimum.accumulate((w + SIDE_RATE*x[:, None])[::-1], axis=0)[::-1] - SIDE_RATE*x[:, None]
    # Use arc distance, not the number of tiny fitted segments or idle poses.
    for _ in range(2):
        result = w.copy()
        for i, s in enumerate(x):
            a, b = np.searchsorted(x, [s-BLEND_M, s+BLEND_M], side="left")
            weights = np.maximum(0., 1.-((x[a:b]-s)/BLEND_M)**2)**2
            result[i] = np.minimum(w[i], np.average(w[a:b], axis=0, weights=weights))
        w = result
    w = np.minimum.accumulate(w - SIDE_RATE*x[:, None], axis=0) + SIDE_RATE*x[:, None]
    return np.maximum(0., np.minimum.accumulate((w + SIDE_RATE*x[:, None])[::-1], axis=0)[::-1]
                      - SIDE_RATE*x[:, None])


def _gates(run, use_walls):
    frames = [_frame(s) for s in run]
    x = np.array([run[0]["progress_range_m"][0], *[s["progress_range_m"][1] for s in run]])
    centers = np.asarray([f[0] for f in frames])
    directions = np.asarray([f[1] for f in frames])
    spans = np.array([np.ptp(s["progress_range_m"]) for s in run])
    delta = .5 * spans[:, None] * directions
    starts, ends = centers - delta, centers + delta
    knots = np.vstack((starts[0], .5*(starts[1:]+ends[:-1]), ends[-1]))
    heads = np.vstack((directions[0], directions[1:]+directions[:-1], directions[-1]))
    # Very short pieces have noisy headings. Use a common secant on each join.
    for i in range(1,len(run)):
        lo = max(0, int(np.searchsorted(x,x[i]-.23,side="right"))-1)
        hi = min(len(run), int(np.searchsorted(x,x[i]+.23)))
        chord = knots[hi]-knots[lo]
        if np.linalg.norm(chord)>EPS and np.min(directions[i-1:i+1] @ chord) > .7*np.linalg.norm(chord):
            heads[i] = chord
    heads /= np.maximum(EPS,np.linalg.norm(heads,axis=1))[:,None]
    normal = heads[:,::-1] * [-1.,1.]
    lower = np.asarray([s["taper_start_m"] for s in run])
    upper = np.asarray([s["taper_end_m"] for s in run])
    cap = np.vstack((lower[0], np.minimum(upper[:-1], lower[1:]), upper[-1]))
    # Avoid propagating a one-sided ray grazing a bad tread seam hundreds
    # of millimetres upstream. The original solid still caps both sides.
    cap = np.maximum(cap, np.minimum(.18, .5*cap.sum(axis=1))[:,None])
    if use_walls:
        # Nominal travel width is independent of how an oblique ray happened
        # to intersect a single stair nose. Physical walls always take priority.
        radius = np.array([.52 if s["kind"]=="stairs" else .35 for s in run])
        cap = np.repeat(np.r_[radius[0], np.minimum(radius[1:],radius[:-1]),radius[-1]][:,None],2,axis=1)
    else:
        cap = np.minimum(cap,.35)
    widths = _limits(x,cap)
    left = knots + normal * widths[:,0,None]
    right = knots - normal * widths[:,1,None]
    return np.stack((left,right),axis=1), widths


def _planes(corners, roots):
    # Every observed state must remain inside its own cell, including small
    # reversals at a stop. Only points on this one temporal span may contribute.
    shape = MultiPoint(np.round(corners,9)).convex_hull
    if shape.geom_type != "Polygon" or shape.area < EPS**2:
        return None
    exterior = shape.exterior if shape.exterior.is_ccw else shape.reverse().exterior
    ring = np.array(exterior.coords)
    normals = np.diff(ring,axis=0)[:,::-1] * [1.,-1.]
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    b = (ring[:-1]*normals).sum(axis=1)
    if len(roots):
        b = np.maximum(b,(roots @ normals.T).max(axis=0) + 4*EPS)
    return normals,b



def _wall_cell(old, parent):
    """Use the measured parent's exact walls in place of artificial window ends.

    Only a supported full-height XY extrusion is eligible. Floor and roof still
    come from measured motion. Keep every original wall for special cuts (e.g.
    passages, sloping ceilings, jumps) by falling back to the input footprint.
    """
    if (not parent or old.get("height_source") != "body_sweep" or not old.get("has_support")
            or not np.allclose(parent["support_plane"],old["environment_support_plane"],atol=EPS,rtol=0)
            or abs(parent["height_m"]-old["environment_clearance_m"])>EPS):
        return old
    a,b = np.asarray(old["A"]),np.asarray(old["b"])
    vertical = abs(a[:,2])>EPS
    return dict(old,A=parent["A"]+a[vertical].tolist(),b=parent["b"]+b[vertical].tolist(),
                footprint_xy_m=np.asarray(parent["vertices"])[:4,:2].tolist())


def _sweep(corners, along, start, end):
    """Inscribed round joins on the outside of a bend and flat trajectory ends."""
    points = [*corners.reshape(4,2)]
    for k,external in enumerate((start,end)):
        if external:
            continue
        left,right = corners[k]
        center = .5*(left+right)
        radius = .5*np.linalg.norm(left-right)
        phase = np.arange(24)*(np.pi/12.)
        points.extend(center + radius*np.c_[np.cos(phase),np.sin(phase)])
    return np.asarray(points)


def smooth_outline(spec, rows, environment=None, *, overlap=True, seam_m=SEAM_M):
    if environment is not None and spec["environment_identity"] != environment["identity"]:
        raise ValueError("Geometry bound to a different environment")
    use_walls = bool(environment and spec.get("task") != "under_table" and not spec.get("support_jumps"))
    parents = {c["id"]:c for c in environment["cells"]} if use_walls else {}
    if not spec.get("width_taper"):
        return spec, rows
    original = {c["id"]:c for c in spec["cells"]}
    cells, segments = [], []
    source = spec["segments"]
    cuts = [0]
    jumps = {s["state_index"] for s in spec.get("support_jumps",())}
    for i in range(1,len(source)):
        a,b = source[i-1],source[i]
        # A switchback, unsupported interval or airborne jump is a new run.
        if (not a["cell_ids"] or not b["cell_ids"] or b["state_range"][0] in jumps
                or np.dot(a["tangent_xy"],b["tangent_xy"]) <= 0.):
            cuts.append(i)
    cuts.append(len(source))
    for first,stop in zip(cuts,cuts[1:]):
        run = source[first:stop]
        gates,widths = _gates(run,use_walls)
        for i,s in enumerate(run):
            samples = rows[slice(*s["state_range"])]
            roots = np.asarray([r["root_xyz_m"][:2] for r in samples if r["covered"]])
            _,along,_ = _frame(s)
            corners = gates[i:i+2].copy()
            if i == 0:
                corners[0] -= along*spec["parameters"]["extension_per_end_m"]
            elif overlap and not use_walls:
                # At an oblique join the two clips can round a shared edge in
                # opposite directions. Overlap the *proposals* by 1 mm per end.
                # Each is still intersected with its own measured convex cell.
                corners[0] -= along*seam_m
            if i+1 == len(run):
                corners[1] += along*spec["parameters"]["extension_per_end_m"]
            elif overlap and not use_walls:
                corners[1] += along*seam_m
            shell = _sweep(corners,along,i==0,i+1==len(run)) if use_walls else corners.reshape(4,2)
            planes = _planes(shell,roots) if len(run)>1 and len(roots) else None
            kept = []
            for name in s["cell_ids"]:
                old = original[name]
                base = _wall_cell(old,parents.get(old.get("environment_cell_id"))) if use_walls else old
                new = _clip(base,planes,along,rebuild=base is not old) if planes is not None else old
                if new is not None:
                    kept.append(new)
            cells.extend(kept)
            segments.append(dict(s,cell_ids=[c["id"] for c in kept],
                outline_start_xy_m=gates[i].tolist(),outline_end_xy_m=gates[i+1].tolist(),
                outline_start_m=widths[i].tolist(),outline_end_m=widths[i+1].tolist()))
    out = dict(spec,segments=segments,cells=cells,outline={
        "method":"shared_cross_sections_v1","source_identity":spec["identity"],
        "max_side_change_m_per_m":SIDE_RATE,"smoothing_radius_m":BLEND_M,
        "run_starts":cuts[:-1]})
    if overlap and not use_walls:
        out["outline"].update(method="shared_cross_sections_v2", overlap_per_end_m=seam_m)
    out.pop("identity")
    result = refresh_sections(out,rows)
    ids = {c["id"] for c in cells}
    for before,after in zip(rows,result,strict=True):
        if not set(after.get("height_cell_ids",())) <= ids:
            raise ValueError("Outline lost a measured height cell")
        if before["covered"] != after["covered"] or (not use_walls and after["covered"] and any(
                after[k] > before[k]+EPS for k in ("left_clearance_m","right_clearance_m"))):
            raise ValueError("Outline changed coverage or widened free space")
    return seal(out),result
