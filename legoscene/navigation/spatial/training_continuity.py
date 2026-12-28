"""Continuous checks for the training corridor. Never extend a parent free-space cell."""
import numpy as np
from .training_outline import smooth_outline

TOL_M = 1.e-6


def uncovered_chords(spec, rows):
    """Clip each 3D root chord against the union of closed half-space systems, in metres."""
    xyz = np.array([r['root_xyz_m'] for r in rows], float)
    if len(xyz)<2 or not np.isfinite(xyz).all() or not spec['cells']:
        raise ValueError('Invalid motion input')
    available = np.zeros(len(xyz), bool)
    whole = np.zeros(len(xyz)-1, bool)
    systems = []
    for cell in spec['cells']:
        a,b = np.asarray(cell['A'], float), np.asarray(cell['b'], float)
        scale = np.linalg.norm(a,axis=1)
        if np.any(scale<=0.) or not np.isfinite(scale).all() or not np.isfinite(b).all():
            raise ValueError('Invalid halfspaces')
        rhs = b + TOL_M*scale
        inside = (xyz @ a.T <= rhs).all(axis=1)
        available |= inside
        whole |= inside[1:] & inside[:-1]
        systems.append((a, rhs))
    if not available.all():
        raise ValueError('Uncovered motion state')
    # For each residual chord solve a linear interval against each convex cell.
    bad = []
    for i in np.flatnonzero(~whole):
        start = xyz[i]
        delta = xyz[i+1]-start
        length = np.linalg.norm(delta)
        spans = []
        for a,b in systems:
            room = b-a@start
            change = a@delta
            if np.any((room<0.) & (room<change)):
                continue
            negative = change<0.
            positive = change>0.
            lo = max(0.,float(np.max(room[negative]/change[negative],initial=0.)))
            hi = min(1.,float(np.min(room[positive]/change[positive],initial=1.)))
            if hi>=lo:
                spans.append((lo,hi))
        end = 0.
        lost = 0.
        for lo,hi in sorted(spans):
            lost += max(lo-end,0.)
            end = max(end,hi)
        missing = (lost+1.-end)*length
        if missing>TOL_M:
            bad.append((int(i),float(missing)))
    return bad


def continuous_outline(spec, rows, environment):
    # Start at the archived width. Only overlapping proposals change; clip each
    # against its own input polytope, preserving table undersides and supports.
    for seam_m in (.001,.002,.004,.008):
        candidate, samples = smooth_outline(spec,rows,environment,overlap=True,seam_m=seam_m)
        bad = uncovered_chords(candidate,samples)
        if not bad:
            return candidate,samples
        if candidate.get('outline',{}).get('method')!='shared_cross_sections_v2':
            break
    raise ValueError(f'Training corridor leaves a root chord uncovered at state {bad[0][0]}')
