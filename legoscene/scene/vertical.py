"""Programmatic stair sizing, landing access and connected floor geometry."""

from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import linemerge, unary_union

from .layout import footprint


def stair_dimensions(height, settings):
    if not math.isfinite(height) or height <= 0:
        raise ValueError("Stair floor-to-floor height must be finite and positive")
    if height - settings.floor_thickness_m - settings.ceiling_thickness_m < settings.stair_min_headroom_m:
        raise ValueError("Floor height cannot provide stair headroom")
    if settings.door_double_width_m < settings.stair_width_m:
        raise ValueError("Double doorway clear width is smaller than stair flight width")
    if settings.door_height_m < settings.stair_min_headroom_m:
        raise ValueError("Doorway clear height is smaller than stair headroom")
    risers = max(4, 2 * math.ceil(height / (2 * settings.stair_max_rise_m)))
    half = risers // 2
    width = 2 * settings.stair_width_m + settings.stair_gap_m
    length = 2 * settings.stair_landing_m + (half - 1) * settings.stair_tread_m
    margin = settings.wall_thickness_m / 2 + .01
    door_margin = max(settings.wall_thickness_m / 2, settings.door_frame_thickness_m)
    return {"risers": risers, "rise_m": height / risers, "half": half,
            "width_m": width, "length_m": length,
            "core_width_m": math.ceil(max(width + 2 * margin,
                settings.door_double_width_m + 2 * door_margin) - 1e-9),
            "core_length_m": math.ceil(length + 2 * margin - 1e-9)}


def _shaft_dimensions(vertices, height, settings):
    polygon = Polygon(vertices)
    x0, y0, x1, y1 = polygon.bounds
    if not polygon.is_valid or not polygon.equals(box(x0, y0, x1, y1)):
        raise ValueError("Stair shaft must be an axis-aligned rectangle")
    dimensions = stair_dimensions(height, settings)
    width, length = sorted((x1 - x0, y1 - y0))
    margin = settings.wall_thickness_m / 2 + .01
    if width + 1e-7 < dimensions["width_m"] + 2 * margin or length + 1e-7 < dimensions["length_m"] + 2 * margin:
        raise ValueError(f"Stair core is {width:.3f}x{length:.3f} m; requires at least "
            f"{dimensions['width_m'] + 2 * margin:.3f}x{dimensions['length_m'] + 2 * margin:.3f} m. "
            "Regenerate the floorplan with computed stair core dimensions")
    return polygon, dimensions


def _line_parts(geometry):
    if geometry.geom_type == "LineString":
        return [geometry] if geometry.length > 1e-7 else []
    return [line for part in getattr(geometry, "geoms", []) for line in _line_parts(part)]


def plan_stair_access(floorplans, height, settings):
    """Find a common, usable short-end doorway before furnishing any floor."""
    plans = [floorplans[i] for i in sorted(floorplans)]
    if any(n.get("type", "").lower() == "elevator" for p in plans for n in p["nodes"]):
        raise ValueError("Elevator cores are unsupported; regenerate a stair-only floorplan")
    if len(plans) < 2:
        return {i: {} for i in floorplans}
    cores = [{n["id"]: n for n in p["nodes"] if n.get("type", "").lower() == "stair"} for p in plans]
    if not any(cores):
        return {i: {} for i in floorplans}  # Missing stairs are reported by the physical stair stage.
    if not cores[0] or any(set(c) != set(cores[0]) for c in cores[1:]):
        raise ValueError("Every floor must contain the same stair cores")
    result = {i: {} for i in floorplans}
    minimum = settings.door_double_width_m + 2 * max(settings.wall_thickness_m / 2, settings.door_frame_thickness_m)
    for core in sorted(cores[0]):
        polygon, dimensions = _shaft_dimensions(cores[0][core]["polygon"], height, settings)
        if any(not polygon.equals(Polygon(c[core]["polygon"])) for c in cores[1:]):
            raise ValueError(f"Stair shafts must align across floors: {core}")
        x0, y0, x1, y1 = polygon.bounds
        short_ends = [LineString([(x0, y0), (x1, y0)]), LineString([(x0, y1), (x1, y1)])] if x1-x0 <= y1-y0 else [
            LineString([(x0, y0), (x0, y1)]), LineString([(x1, y0), (x1, y1)])]
        choices = []
        for edge in short_ends:
            # Overlay splits raster boundaries at every collinear vertex.
            # Merge within one owner, then remove those vertices before intersecting floors.
            intervals = [[(n["id"], segment) for n in p["nodes"] if n.get("polygon") and n["id"] not in cores[0]
                          for segment in _line_parts(linemerge(_line_parts(
                              edge.intersection(Polygon(n["polygon"], n.get("holes", [])).boundary))).simplify(0))
                          if segment.length >= minimum - 1e-7] for p in plans]
            common = edge
            for candidates in intervals:
                common = common.intersection(unary_union([line for _, line in candidates]))
            # Keep one owner on each floor; never span a room junction.
            for candidates in intervals:
                common_parts = []
                for part in _line_parts(common):
                    for _, candidate in candidates:
                        common_parts.extend(_line_parts(part.intersection(candidate)))
                common = unary_union(common_parts)
            for segment in _line_parts(common):
                if segment.length >= minimum - 1e-7 and all(any(line.buffer(1e-7).covers(segment) for _, line in c) for c in intervals):
                    choices.append((segment, intervals))
        if not choices:
            raise ValueError(f"No common short-end landing access wide enough for stair {core}")
        segment, owners = min(choices, key=lambda c: (-c[0].length, tuple(sorted(c[0].coords))))
        coords = list(map(list, sorted(segment.coords)))
        for (index, _), candidates in zip(sorted(floorplans.items()), owners):
            neighbor = min(name for name, line in candidates if line.buffer(1e-7).covers(segment))
            result[index][core] = {"neighbor": neighbor, "segment": coords, "dimensions": dimensions}
    return result


def realize_stair_doors(scene):
    """Apply planned platform access while preserving ordinary door planning."""
    access = scene.get("stair_access", {})
    if not access:
        return
    scene["doors"] = [d for d in scene["doors"] if not any(r in access for r in (d["room0"], d["room1"]))]
    scene["room_pairs"] = [p for p in scene.get("room_pairs", []) if not any(r in access for r in p)]
    for core, entry in access.items():
        segment = LineString(entry["segment"])
        pair = [entry["neighbor"], core]
        walls = []
        for owner in pair:
            candidates = [w for w in scene["walls"] if w["roomId"] == owner and not w["id"].endswith("|exterior")
                          and LineString(w["segment"]).buffer(1e-7).covers(segment)]
            if not candidates:
                raise ValueError(f"Landing access wall missing for stair {core}: {owner}")
            walls.append(min(candidates, key=lambda w: w["id"])["id"])
        scene["doors"].append({"id": f"stair_access|{core}", "assetId": None,
            "room0": pair[0], "room1": pair[1], "wall0": walls[0], "wall1": walls[1],
            "connection_type": "doorframe", "size": "double", "style": "N/A",
            "connectionSegment": entry["segment"], "assetPosition": {}, "holePolygon": []})
        scene.setdefault("room_pairs", []).append(pair)


def add_core_access(scene, settings):
    """Validate available stair space for callers using the local scene schema."""
    access = {}
    for room in scene["rooms"]:
        if room.get("type", "").lower() == "elevator":
            raise ValueError("Elevator cores are unsupported")
        if room.get("type", "").lower() != "stair":
            continue
        polygon, dimensions = _shaft_dimensions(room["vertices"], scene["floor_height_m"], settings)
        x0, y0, x1, y1 = polygon.bounds
        long_axis = 1 if x1-x0 <= y1-y0 else 0
        allowed = [w["id"] for w in scene["walls"] if room["id"] in w["rooms"] and len(w["rooms"]) == 2
                   and abs(w["segment"][0][long_axis] - w["segment"][1][long_axis]) < 1e-7]
        if not allowed:
            raise ValueError(f"Stair has no shared short-end wall for landing access: {room['id']}")
        access[room["id"]] = {"allowed_wall_ids": allowed, "stair_dimensions": dimensions}
    scene["core_access"] = access
    return scene


def align_core_access(scenes):
    """Choose a common landing end for the local geometry helper interface."""
    for core in sorted(scenes[0].get("core_access", {})):
        choices = []
        for scene in scenes:
            ends = {}
            room = next(r for r in scene["rooms"] if r["id"] == core)
            x0, y0, x1, y1 = Polygon(room["vertices"]).bounds
            axis = 1 if x1-x0 <= y1-y0 else 0
            for wall in scene["walls"]:
                if wall["id"] in scene["core_access"][core]["allowed_wall_ids"]:
                    end = round(wall["segment"][0][axis], 6)
                    if end not in ends or wall["length_m"] > ends[end]["length_m"]:
                        ends[end] = wall
            choices.append(ends)
        common = set(choices[0]).intersection(*(set(c) for c in choices[1:]))
        if not common:
            raise ValueError(f"No shared landing end across floors: {core}")
        end = min(common, key=lambda e: (-min(c[e]["length_m"] for c in choices), e))
        for scene, candidates in zip(scenes, choices):
            wall = candidates[end]
            scene["core_access"][core].update(allowed_wall_ids=[wall["id"]], landing_coordinate=end)
            scene["required_connections"] = [p for p in scene["required_connections"] if core not in p]
            scene["required_connections"].append(sorted(wall["rooms"]))


def build_vertical_geometry(scenes, settings):
    """Create each inter-floor flight once, with guards and open undersides."""
    scenes = sorted(scenes, key=lambda s: s["floor_index"])
    for scene in scenes:
        if any(r.get("type", "").lower() == "elevator" for r in scene["rooms"]):
            raise ValueError("Elevator cores are unsupported")
        scene["stairs_geometry"] = []
        scene["vertical_validation"] = []
    core_sets = [{r["id"] for r in s["rooms"] if r.get("type", "").lower() == "stair"} for s in scenes]
    if any(c != core_sets[0] for c in core_sets[1:]):
        raise ValueError("Every floor must contain the same stair cores")
    for lower, upper in zip(scenes, scenes[1:]):
        if upper["floor_index"] != lower["floor_index"] + 1:
            raise ValueError("Stair floors must be consecutive")
        height = upper["elevation_m"] - lower["elevation_m"]
        cores = [r for r in lower["rooms"] if r.get("type", "").lower() == "stair"]
        if not cores:
            raise ValueError("Multi-floor building has no staircase")
        for room in cores:
            polygon, dimensions = _shaft_dimensions(room["vertices"], height, settings)
            target = next((r for r in upper["rooms"] if r["id"] == room["id"] and r.get("type", "").lower() == "stair"), None)
            if target is None or not polygon.equals(Polygon(target["vertices"])):
                raise ValueError("Stair shafts must align across floors")
            centers = []
            for scene in (lower, upper):
                entries = [d for d in scene["doors"] if room["id"] in d["rooms"]]
                if len(entries) != 1:
                    raise ValueError("Each stair floor requires exactly one landing access")
                door = entries[0]
                if door.get("clear_width_m", settings.stair_width_m) + 1e-7 < settings.stair_width_m:
                    raise ValueError("Stair entrance clear width is smaller than flight width")
                if door.get("clear_height_m", settings.stair_min_headroom_m) + 1e-7 < settings.stair_min_headroom_m:
                    raise ValueError("Stair entrance cannot provide headroom")
                centers.append(np.array(door["center_xy_m"]))
            x0, y0, x1, y1 = polygon.bounds
            width_axis = 0 if x1-x0 <= y1-y0 else 1
            axis = np.array((0., 1.)) if width_axis == 0 else np.array((1., 0.))
            cross = np.array((1., 0.)) if width_axis == 0 else np.array((0., 1.))
            origin = np.array((x0, y0))
            if np.mean([np.dot(p-origin, axis) for p in centers]) > max(x1-x0, y1-y0)/2:
                origin = origin + axis * max(x1-x0, y1-y0)
                axis = -axis
            if any(abs(np.dot(p-origin, axis)) > 1e-6 for p in centers):
                raise ValueError("Stair access doors must be on the same landing end across floors")
            margin = settings.wall_thickness_m/2 + .01
            origin = origin + (axis+cross)*margin
            clear_width = min(x1-x0, y1-y0)-2*margin
            landing, width = settings.stair_landing_m, settings.stair_width_m
            run = (dimensions["half"]-1)*settings.stair_tread_m
            yaw = math.degrees(math.atan2(cross[1], cross[0]))
            parts = lower["stairs_geometry"]

            def part(name, cx, cy, w, depth, bottom, top, kind):
                center = origin + cross*cx + axis*cy
                surface = footprint((w, depth, top-bottom), center, yaw)
                if (not polygon.buffer(1e-7).covers(surface) or top <= bottom
                        or top > height + upper["wall_height"] + 1e-7):
                    raise ValueError(f"Invalid stair component {room['id']}/{name}")
                parts.append({"name": room["id"]+"_"+name, "room_id": room["id"], "kind": kind,
                    "center": [float(center[0]), float(center[1]), lower["elevation_m"]+(bottom+top)/2],
                    "dimensions": [w, depth, top-bottom], "yaw_deg": yaw})

            rise, half = dimensions["rise_m"], dimensions["half"]
            thickness = settings.floor_thickness_m
            guard, guard_height = settings.stair_guard_thickness_m, settings.stair_guard_height_m
            part("mid_landing", clear_width/2, landing+run+landing/2, clear_width, landing,
                 half*rise-thickness, half*rise, "landing")
            # Extend to the shaft boundary so the landing meets the adjacent
            # floor through the doorway, including the half-wall threshold.
            part("upper_landing", clear_width/2, (landing-margin)/2, clear_width, landing+margin,
                 height-thickness, height, "landing")
            for i in range(1, half):
                for label, cx, cy, level, inner in (
                    ("up", width/2, landing+(i-.5)*settings.stair_tread_m, i*rise, width+guard/2),
                    ("return", clear_width-width/2, landing+run-(i-.5)*settings.stair_tread_m,
                     (half+i)*rise, clear_width-width-guard/2)):
                    part(f"{label}_{i}", cx, cy, width, settings.stair_tread_m,
                         level-min(thickness, rise), level, "tread")
                    part(f"{label}_guard_{i}", inner, cy, guard, settings.stair_tread_m,
                         level, level+guard_height, "guard")
            gap = clear_width-2*width
            part("mid_guard", clear_width/2, landing+run-guard/2, gap, guard,
                 half*rise, half*rise+guard_height, "guard")
            guard_width = clear_width-width if upper is scenes[-1] else gap
            guard_center = guard_width/2 if upper is scenes[-1] else clear_width/2
            part("upper_guard", guard_center, landing+guard/2, guard_width, guard,
                 height, height+guard_height, "guard")
            lower["vertical_validation"].append({"room_id": room["id"], "upper_floor": upper["floor_index"],
                "passed": True, **dimensions, "scope": "geometry_bounds_rises_landings_access_and_headroom"})
    # Test clear space above all tread/landing surfaces against the actual stack.
    solids = [(p, footprint(p["dimensions"], p["center"][:2], p["yaw_deg"]))
              for s in scenes for p in s["stairs_geometry"] if p["kind"] in {"tread", "landing"}]
    for p, poly in solids:
        top = p["center"][2]+p["dimensions"][2]/2
        overhead = [q["center"][2]-q["dimensions"][2]/2-top for q, other in solids
                    if q is not p and q["center"][2]-q["dimensions"][2]/2 >= top-1e-7
                    and poly.intersection(other).area > 1e-7]
        if overhead and min(overhead) < settings.stair_min_headroom_m-1e-7:
            raise ValueError(f"Insufficient stair headroom above {p['name']}")
