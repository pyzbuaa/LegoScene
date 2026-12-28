"""Bilingual directions grounded in the measured motion of a successful episode."""
import math
import re

import numpy as np

from ..locomotion.trajectory import wrap, yaw


def _simplified_legs(xyz, stairs):
    """Simplify body sway, preserving corners and the slope breaks at landings."""
    points = xyz.copy()
    # Crouching is not a change of floor. On stairs, give landings extra weight.
    points[:, 2] *= 1.6 if stairs else 0.
    pending = [(0, len(points) - 1)]
    while pending:
        i, j = pending.pop()
        if j > i + 1:
            chord = points[j] - points[i]
            offsets = points[i+1:j] - points[i]
            fraction = np.clip((offsets @ chord) / max(float(chord @ chord), 1e-9), 0., 1.)
            errors = np.linalg.norm(offsets - fraction[:, None] * chord, axis=1)
            k = int(errors.argmax())
            if errors[k] > .20:
                split = i + k + 1
                pending.extend([(split, j), (i, split)])
                continue
        dx, dy, dz = xyz[j] - xyz[i]
        horizontal = math.hypot(dx, dy)
        if horizontal < .10:
            continue
        rise = stairs and abs(dz) >= .15 and abs(dz) > .10 * horizontal
        distance = math.hypot(horizontal, dz) if rise else horizontal
        yield math.atan2(dy, dx), distance, (1 if dz > 0 else -1) if rise else 0


def _legs(xyz, stairs):
    """Preserve a short measured flight when level approaches dilute its slope."""
    legs = list(_simplified_legs(xyz, stairs))
    if not stairs or any(rise for _, _, rise in legs) or len(xyz) < 5:
        yield from legs
        return
    dz = xyz[-1, 2] - xyz[0, 2]
    if abs(dz) >= .19:
        # Select the last departure from the starting height band and the
        # first arrival at the terminal band. Keep the original .15 m rise,
        # .10 grade, displacements, and all corners of the measured path.
        progress = (xyz[:, 2] - xyz[0, 2]) / dz
        # Small root oscillations at the first and last riser can enter the
        # outer band prematurely. Require measured displacement and slope at
        # every candidate scale, without deriving either from the task name.
        for band in (.08, .12, .16):
            end = int(np.flatnonzero(progress >= 1.-band)[0])
            start = int(np.flatnonzero(progress[:end] <= band)[-1])
            flight = list(_simplified_legs(xyz[start:end+1], True))
            if any(rise for _, _, rise in flight):
                yield from _simplified_legs(xyz[:start+1], True)
                yield from flight
                yield from _simplified_legs(xyz[end:], True)
                return
    yield from legs


def _turn(before, after):
    degrees = math.degrees(wrap(after - before))
    if abs(degrees) < 25:
        return None
    if abs(degrees) >= 160:
        return "掉头", "Turn around"
    angle = 5 * round(abs(degrees) / 5)
    zh, en = ("左", "left") if degrees > 0 else ("右", "right")
    return f"向{zh}转约{angle}度", f"Turn {en} about {angle} degrees"


def _passage(item, rows, xyz):
    source = item.get("navigation_source", {})
    passage = item["route"].get("overhead_passage") or source.get("overhead_passage", {})
    # Ignore owner suffixes, e.g. a side_table_0_coffee_table_0 is a side table.
    path = passage.get("prim_path", "")
    name = path.split("/Objects/")[1].split("/")[0] if "/Objects/" in path else path.split("/")[-1]
    name = re.split(r"(?:^|_)o\d+_", name.lower(), maxsplit=1)[-1]
    category = re.split(r"_?\d+(?:_|$)", name)[0].replace("_", "")
    coffee = category.endswith(("coffeetable", "teatable", "茶几"))
    table, obj = ("茶几", "coffee table") if coffee else ("桌子", "table")
    short = f"从{table}下面穿过去", f"Go under the {obj}."
    phases = [row.get("posture_phase") for row in rows]
    if "lowering" in phases and "rising" in phases and phases.index("lowering") < phases.index("rising"):
        first, last = phases.index("lowering"), phases.index("rising")
        approach = math.dist(xyz[0, :2], xyz[first, :2])
        exit_distance = math.dist(xyz[last, :2], xyz[-1, :2])
        parts = []
        if approach >= .1:
            parts.append((f"向前走约{approach:.1f}米", f"Go forward about {approach:.1f} m"))
        parts.append((f"压低身体，从{table}下面穿过去", f"Crouch and pass under the {obj}"))
        if exit_distance >= .1:
            parts.append((f"抬起身体，继续向前走约{exit_distance:.1f}米",
                          f"Rise and continue forward about {exit_distance:.1f} m"))
    else:
        parts = [(short[0], short[1].rstrip("."))]
    return short, parts


def _route(item, rows, xyz):
    task = item["task"]
    if task == "under_table":
        return _passage(item, rows, xyz)
    stairs = task in ("upstairs", "downstairs")
    if stairs and (xyz[-1, 2] - xyz[0, 2]) * (1 if task == "upstairs" else -1) <= 0:
        raise ValueError("Recorded elevation is inconsistent with stair direction")
    heading = yaw(rows[0]["root_state"][3:7])
    last_flight = None
    parts = []
    total = 0.
    turned = False
    previous_rise = None
    leg_distance = 0.
    for direction, distance, rise in _legs(xyz, stairs):
        turn = _turn(heading, direction)
        if turn:
            parts.append(turn)
            turned = True
        if not turn and previous_rise == rise:
            # Height changes and body sway can split a straight flight. Keep
            # its measured length but issue only one instruction until a turn.
            parts.pop()
            leg_distance += distance
        else:
            heading = direction
            leg_distance = distance
        previous_rise = rise
        total += distance
        zh, en = {0: ("向前走", "Go forward"),
                  1: ("沿楼梯向上走", "Go up the stairs"),
                  -1: ("沿楼梯向下走", "Go down the stairs")}[rise]
        parts.append((f"{zh}约{leg_distance:.1f}米", f"{en} about {leg_distance:.1f} m"))
        if rise:
            last_flight = len(parts) - 1
    if not parts:
        raise ValueError("No measurable displacement in the physical trajectory")
    if item["route"].get("goal_yaw_rad") is not None:
        turn = _turn(heading, yaw(rows[-1]["root_state"][3:7]))
        if turn:
            parts.append(turn)
    if stairs:
        start, end = item["start_floor"], item["goal_floor"]
        if last_flight is None:
            raise ValueError("No measured stair flight in the recorded trajectory")
        parts.insert(last_flight + 1, (f"到达{end}层", f"Reach floor {end}"))
        parts[0] = (f"从{start}层出发，" + parts[0][0], f"Start on floor {start}. " + parts[0][1])
        return (("上楼", "Go upstairs.") if task == "upstairs" else ("下楼", "Go downstairs.")), parts
    zh, en = ("在平地上走", "Walk on level ground for") if turned else ("向前走", "Go forward")
    return (f"{zh}约{total:.1f}米", f"{en} about {total:.1f} m."), parts


def recorded_instructions(item, rows, language):
    """Create one instruction record, keeping both variants on the same episode."""
    profile = item["collection_profile"]
    if profile not in ("action", "journey") or language not in ("zh", "en"):
        raise ValueError("Unsupported collection profile or language")
    if len(rows) < 2 or rows[-1].get("action_kind") != "stop":
        raise ValueError("Instructions require a completed recording with a terminal stop")
    xyz = np.asarray([row["root_state"][:3] for row in rows], dtype=float)
    if xyz.shape != (len(rows), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite XYZ measurements")
    from .quality import require_clean
    require_clean(item, rows)
    short, parts = _route(item, rows, xyz)
    source = item.get("navigation_source", {})
    provided = source.get("provided_instruction")
    goal = source.get("instruction") or {}
    category = (source.get("goal") or {}).get("category")
    if category and category != "unknown" and not goal:
        name = category.replace("_", " ")
        goal = {"zh": f"走到{name}旁", "en": f"Go to the {name}"}
    if goal.get("zh") or goal.get("en"):
        parts.append((goal.get("zh", "").rstrip("。"), goal.get("en", "").rstrip(".")))
    parts.append(("停下", "Stop"))
    short = dict(zip(("zh", "en"), short))
    detailed = {"zh": "，".join(z for z, _ in parts if z) + "。",
                "en": ". ".join(e for _, e in parts if e) + "."}
    result = {key: item[key] for key in ("episode_id", "task", "collection_profile", "start_floor", "goal_floor")}
    result.update(language=language, short=short, detailed=detailed,
                  instruction=(short if profile == "action" else detailed)[language],
                  method="measured_route_" + profile)
    if provided:
        result.update(provided_instruction=provided, instruction=provided, method="provided_instruction")
    return result
