"""Replace undersized interior door plans with traversable open connections."""

import copy
import math

from shapely.geometry import LineString
from shapely.ops import unary_union

from ...progress import warning
from .walls import WallGenerator


def _line(points):
    return LineString([(p["x"], p["z"]) if isinstance(p, dict) else p for p in points])


def _parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry] if geometry.length > 1e-7 else []
    if geometry.geom_type not in {"MultiLineString", "GeometryCollection"}:
        return []
    return [line for part in geometry.geoms for line in _parts(part)]


def _points(line):
    return [{"x": x, "y": 0., "z": z} for x, z in line.coords]


def _remove_segment(scene, line, owners):
    """Split overlapping wall faces, preserving unrelated wall and door segments."""
    replacements = {}
    updated = []
    for wall in scene["walls"]:
        original = LineString(wall["segment"])
        if wall["roomId"] not in owners or original.intersection(line).length < 1e-7:
            updated.append(copy.deepcopy(wall))
            continue
        if wall["id"].endswith("|exterior"):
            raise ValueError("Cannot remove an exterior wall for an interior open connection")
        parts = _parts(original.difference(line))
        replacements[wall["id"]] = []
        for i, part in enumerate(parts):
            result = copy.deepcopy(wall)
            a, b = list(part.coords)[0], list(part.coords)[-1]
            result.update(segment=[list(a), list(b)], width=part.length)
            if len(parts) > 1:
                result["id"] = f"{wall['id']}|open_part|{i}"
            if "polygon" in result:
                height = result.get("height", scene["wall_height"])
                result["polygon"] = [{"x": x, "y": y, "z": z}
                                     for (x, z), y in ((a, height), (b, height), (b, 0.), (a, 0.))]
            replacements[wall["id"]].append(result)
            updated.append(result)

    # Keep native adjacency references consistent with the shortened wall faces.
    by_id = {wall["id"]: wall for wall in updated}
    for wall in updated:
        connections = []
        for connection in wall.get("connected_rooms", []):
            targets = replacements.get(connection["wallId"], [by_id.get(connection["wallId"])])
            for target in targets:
                if target is None:
                    continue
                overlap = _line(connection["intersection"]).intersection(LineString(wall["segment"]))
                overlap = overlap.intersection(LineString(target["segment"]))
                for part in _parts(overlap):
                    result = {**connection, "wallId": target["id"], "intersection": _points(part)}
                    for key, source in (("line0", wall), ("line1", target)):
                        if key in result:
                            result[key] = _points(LineString(source["segment"]))
                    connections.append(result)
        if "connected_rooms" in wall:
            wall["connected_rooms"] = connections
    return updated, replacements


def open_short_connections(scene, settings, placement):
    """Open short shared walls when robot width and wall clearance still fit.

    Door dimensions remain strict. Exterior entrances and vertical-core access
    keep their dedicated geometry requirements.
    """
    rooms = {room["id"]: room for room in scene["rooms"]}
    margin = max(settings.wall_thickness_m / 2, settings.door_frame_thickness_m)
    required_clear_width = 2 * (placement.robot_radius_m + placement.wall_clearance_m)
    for door in list(scene.get("doors", [])):
        if door.get("assetId") is not None or door.get("connection_type") == "open":
            continue
        kind, size = door.get("connection_type") or "doorframe", door.get("size") or "single"
        if kind not in {"doorway", "doorframe"} or size not in {"single", "double"}:
            continue  # The strict door validator reports invalid specifications.
        owners = [door.get("room0"), door.get("room1")]
        if any(owner not in rooms for owner in owners) or owners[0] == owners[1]:
            continue
        if any(rooms[owner].get("roomType", "").lower() in {"stair", "elevator"}
               or rooms[owner].get("type", "").lower() in {"stair", "elevator"}
               or owner in scene.get("stair_access", {}) for owner in owners):
            continue
        try:
            line = _line(door["connectionSegment"])
        except (KeyError, TypeError, ValueError):
            continue
        if (len(line.coords) != 2 or not all(math.isfinite(v) for p in line.coords for v in p)
                or settings.door_height_m > scene["wall_height"] - settings.floor_thickness_m
                - settings.ceiling_thickness_m + 1e-7):
            continue
        width = settings.door_single_width_m if size == "single" else settings.door_double_width_m
        if line.length >= width + 2 * margin - 1e-7:
            continue
        walls = {wall["id"]: wall for wall in scene["walls"]}
        if any(door.get(key) not in walls or
               not LineString(walls[door[key]]["segment"]).buffer(1e-7).covers(line)
               for key in ("wall0", "wall1")):
            continue
        updated, replacements = _remove_segment(scene, line, owners)
        # Account for walls at the two ends and for any other wall crossing the gap.
        half = settings.wall_thickness_m / 2
        usable = (LineString([line.interpolate(half), line.interpolate(line.length - half)])
                  if line.length > 2 * half else LineString())
        obstacles = unary_union([LineString(w["segment"]).buffer(half, cap_style=2) for w in updated])
        clear_width = max((part.length for part in _parts(usable.difference(obstacles))), default=0.)
        if clear_width < required_clear_width - 1e-7:
            raise ValueError(f"Door {door['id']}: {size} opening needs {width + 2 * margin:.3f} m "
                             f"including end clearance; connection has {line.length:.3f} m; "
                             f"open passage has {clear_width:.3f} m clear width, "
                             f"needs {required_clear_width:.3f} m")

        changes = []
        for other in scene["doors"]:
            if other is door:
                continue
            for key in ("wall0", "wall1"):
                if other.get(key) not in replacements:
                    continue
                segment = _line(other["connectionSegment"])
                target = next((wall for wall in replacements[other[key]]
                               if LineString(wall["segment"]).buffer(1e-7).covers(segment)), None)
                if target is None:
                    raise ValueError(f"Door {door['id']}: open connection overlaps door {other['id']}")
                changes.append((other, key, target["id"]))
        scene["walls"] = updated
        scene["doors"].remove(door)
        for other, key, target in changes:
            other[key] = target
        pair = sorted(owners)
        pairs = {tuple(sorted(p)) for p in scene.get("open_room_pairs", [])}
        pairs.add(tuple(pair))
        scene["open_room_pairs"] = [list(p) for p in sorted(pairs)]
        if not any(sorted(p) == pair for p in scene.get("room_pairs", [])):
            scene.setdefault("room_pairs", []).append(pair)
        opened = scene.setdefault("open_walls", {"segments": [], "openWallBoxes": []})
        segment = [list(p) for p in line.coords]
        if segment not in opened["segments"] and segment[::-1] not in opened["segments"]:
            opened["segments"].append(segment)
            opened["openWallBoxes"].extend(WallGenerator().create_rectangles(segment))
        # Later window planning must preserve walls that have already been removed.
        scene["portable_lock_open_walls"] = True
        scene.setdefault("door_connection_fallbacks", []).append({
            "door_id": door["id"], "rooms": pair, "requested_type": kind, "requested_size": size,
            "connection_type": "open", "segment": segment, "clear_width_m": clear_width,
            "required_clear_width_m": required_clear_width,
        })
        warning(f"{owners[0]} ↔ {owners[1]}：短墙改为开放连接，"
                f"净宽 {clear_width:.3f} m，最低要求 {required_clear_width:.3f} m")
