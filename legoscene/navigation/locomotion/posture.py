"""Height commands for a straight, collision-certified WTW overhead crossing."""
import math


STANDING_ROOT_M = .32


def passage_schedule(waypoints, passage):
    """Use directed distance along the crossing, including travel toward -X/-Y."""
    if len(waypoints) != 2 or not passage:
        raise ValueError("A posture change needs one straight certified crossing")
    start, end = waypoints
    axis, sign = passage["axis"], passage["direction"]
    if axis not in (0, 1) or sign not in (-1, 1):
        raise ValueError("Invalid passage direction")
    if (abs(start[1-axis] - end[1-axis]) > 1e-6
            or any(abs(p[2] - passage["floor_z_m"]) > 1e-6 for p in waypoints)):
        raise ValueError("A scheduled crossing needs a level, axis-aligned route")
    near, far = sorted(sign * passage[key][axis] for key in ("lower_xyz_m", "upper_xyz_m"))
    margin = passage["required_exit_clearance_m"] + .04
    entry, leave = near - margin, far + margin
    # The full body must be down before it reaches the opening. Leave
    # additional walking room to settle and regain height before STOP.
    if (not all(math.isfinite(v) for v in (entry, leave, *start, *end))
            or near >= far or margin <= .04
            or entry - sign*start[axis] < .80 - 1e-8 or sign*end[axis] - leave < .59 - 1e-8):
        raise ValueError("Insufficient approach or recovery room for a posture change")
    return dict(axis=axis, sign=sign, entry=entry, leave=leave,
                lower_start=entry-.60, low_by=entry-.25,
                raise_start=leave+.035, upright_by=leave+.34,
                normal_offset_m=.035, low_offset_m=-.14, min_recovered_height_m=.278)


def posture_command(schedule, position, speed):
    """Interpolate the WTW height input from measured progress, never edit a pose."""
    u = schedule["sign"] * position[schedule["axis"]]

    def ramp(a, b):
        v = min(1., max(0., (u-a)/(b-a)))
        return v*v*(3.-2.*v)

    crouch = (ramp(schedule["lower_start"], schedule["low_by"])
              * (1.-ramp(schedule["raise_start"], schedule["upright_by"])))
    offset = (1.-crouch)*schedule["normal_offset_m"] + crouch*schedule["low_offset_m"]
    phase = ("approach" if u < schedule["lower_start"] else "lowering" if u < schedule["low_by"]
             else "low" if u < schedule["raise_start"] else "rising" if u < schedule["upright_by"] else "exit")
    return phase, offset, min(speed, .245 if phase in ("approach", "low") else .195)
