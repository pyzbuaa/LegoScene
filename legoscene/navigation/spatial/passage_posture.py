"""Construct a variable-height execution corridor within a validated passage."""
import numpy as np

from ..locomotion.build_corridor import certify
from ..locomotion.posture import STANDING_ROOT_M, passage_schedule


def apply_passage_posture(route, passage, objects, envelope):
    """Refit an already supported crossing for standing, crouching and standing."""
    from .surface_pipeline import segment_cell

    schedule = passage_schedule(route["waypoints"], passage)
    axis, sign = schedule["axis"], schedule["sign"]
    start, end = np.asarray(route["waypoints"], dtype=float)
    low, high = envelope.root_band_m
    if (not low < .22 < high < schedule["min_recovered_height_m"]
            or abs(passage["required_exit_clearance_m"] - envelope.inflated_half_extent[axis]) > 1e-6
            or abs(passage["max_root_z_under_m"] - start[2] - high) > 1e-6):
        raise ValueError("The passage requires the certified low WTW envelope")

    def point(u):
        p = start.copy()
        p[axis] = sign*u
        return p

    # The outer volumes include WTW spawning at 42 cm and the full transition.
    # The middle one overlaps them only at a safe crouch height.
    upright = (low, .45)
    entry, leave = schedule["entry"], schedule["leave"]
    spans = [(sign * start[axis] - .16, entry, upright),
             (entry - .18, leave + .18, envelope.root_band_m),
             (leave, sign * end[axis] + .16, upright)]
    cells = []
    for i, (a, b, band) in enumerate(spans):
        for width in (.14, .10, .06):
            cell = segment_cell(i, point(a), point(b), (width, width), 0., band=band)
            if certify([cell], objects, envelope.inflated_half_extent)["passed"]:
                cells.append(cell)
                break
        else:
            raise ValueError("No collision-free volume for the overhead posture transition")

    route.update(root_clearance_m=STANDING_ROOT_M, overhead_passage=passage, posture_schedule=schedule)
    return cells
