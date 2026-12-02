"""Local geometry helpers and door reserves for furniture and USD adapters.

The active MANSION structure-planning pipeline is in scene.architecture.
"""

from __future__ import annotations

import math
from collections import deque
from itertools import combinations
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .common import ask_json, save_json
from ..progress import message


def lines(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry]
    return [line for part in geometry.geoms for line in lines(part)]


def complete_partition(floorplan):
    """Assign rasterization remnants to an adjacent room before strict USD checks."""
    result = {**floorplan, "nodes": [dict(node) for node in floorplan["nodes"]]}
    boundary = Polygon(floorplan["boundary"]["polygon"])
    polygons = {i: Polygon(n["polygon"], n.get("holes", []))
                for i, n in enumerate(result["nodes"]) if n.get("polygon")}
    if not boundary.is_valid or any(not p.is_valid or not boundary.buffer(1e-7).covers(p) for p in polygons.values()):
        return result, []  # Let build_structure report invalid input geometry.
    missing = boundary.difference(unary_union(list(polygons.values())))
    gaps = list(missing.geoms) if missing.geom_type == "MultiPolygon" else [missing]
    repairs = []
    for gap in gaps:
        if gap.area <= 1e-5:
            continue
        candidates = []
        for i, polygon in polygons.items():
            node = result["nodes"][i]
            if str(node.get("type", "")).lower() in {"stair", "elevator"}:
                continue
            shared = polygon.boundary.intersection(gap.boundary).length
            joined = polygon.union(gap)
            if shared > 1e-6 and joined.geom_type == "Polygon" and joined.is_valid:
                candidates.append((0 if node.get("type", "").lower() == "main" else 1,
                                   -shared, node["id"], i, joined))
        if not candidates:
            raise ValueError(f"Unassigned area cannot join a non-core room: {gap.area:.4f} m2")
        _, _, _, i, joined = min(candidates, key=lambda row: row[:3])
        node = result["nodes"][i]
        repairs.append({"room_id": node["id"], "added_area_m2": gap.area,
                        "before_area_m2": polygons[i].area, "after_area_m2": joined.area,
                        "reason": "Unassigned raster fragment joined along a shared boundary"})
        node.update(polygon=list(map(list, joined.exterior.coords)),
                    holes=[list(map(list, ring.coords)) for ring in joined.interiors])
        polygons[i] = joined
    return result, repairs


def build_structure(floorplan, *, wall_height, wall_thickness):
    boundary = Polygon(floorplan["boundary"]["polygon"])
    if not boundary.is_valid or boundary.is_empty:
        raise ValueError("Invalid building boundary")
    rooms = []
    unrealized = []
    polygons = {}
    for node in floorplan["nodes"]:
        if (
            not isinstance(node["id"], str)
            or not node["id"].strip()
            or node["id"] in {".", ".."}
            or any(c in node["id"] for c in "/\\")
        ):
            raise ValueError("Room IDs must be nonempty local names")
        if not node.get("polygon"):
            if node.get("type", "").lower() != "area":
                unrealized.append({"id": node["id"], "type": node.get("type"), "reason": "No grown geometry; parent partition retained"})
            continue
        polygon = Polygon(node["polygon"], node.get("holes", []))
        if not polygon.is_valid or polygon.area <= 0 or not boundary.buffer(1e-7).covers(polygon):
            raise ValueError(f"Invalid or out-of-bound room: {node['id']}")
        if node["id"] in polygons:
            raise ValueError(f"Duplicate room ID: {node['id']}")
        polygons[node["id"]] = polygon
        rooms.append(
            {**node, "vertices": node["polygon"], "roomType": node["id"], "area": polygon.area}
        )
    for a, b in combinations(polygons, 2):
        if polygons[a].intersection(polygons[b]).area > 1e-6:
            raise ValueError(f"Overlapping rooms: {a}, {b}")
    missing = boundary.difference(unary_union(list(polygons.values())))
    if missing.area > 1e-5:
        raise ValueError(f"Floorplan leaves {missing.area:.4f} square metres unassigned")
    segments = unary_union([polygon.simplify(0).boundary for polygon in polygons.values()])
    walls = []
    for line in lines(segments):
        for a, b in zip(line.coords, list(line.coords)[1:]):
            segment = LineString([a, b])
            midpoint = segment.interpolate(0.5, normalized=True)
            owners = sorted(
                rid for rid, poly in polygons.items() if poly.boundary.distance(midpoint) < 1e-6
            )
            if not owners or len(owners) > 2 or segment.length < 1e-6:
                raise ValueError("Invalid shared-wall ownership")
            walls.append(
                {
                    "id": f"wall_{len(walls)}",
                    "segment": [list(a), list(b)],
                    "rooms": owners,
                    "length_m": segment.length,
                    "openings": [],
                }
            )
    adjacency = {}
    for wall in walls:
        if len(wall["rooms"]) == 2:
            pair = tuple(wall["rooms"])
            adjacency.setdefault(pair, []).append(wall["id"])
    # MANSION rebuilds geometric adjacency and routes missing original links via it.
    graph = {rid: set() for rid in polygons}
    for a, b in adjacency:
        graph[a].add(b)
        graph[b].add(a)
    main = next((r["id"] for r in rooms if r.get("type", "").lower() == "main"), rooms[0]["id"])
    required = {tuple(sorted((edge["source"], edge["target"])))
                for edge in floorplan.get("edges", [])
                if tuple(sorted((edge["source"], edge["target"]))) in adjacency}
    for rid in polygons:
        if rid == main:
            continue
        queue, parents, costs = deque([main]), {main: None}, {main: 0}
        while queue:
            current = queue.popleft()
            for neighbor in sorted(graph[current]):
                extra = int(tuple(sorted((current, neighbor))) not in required)
                cost = costs[current] + extra
                if cost < costs.get(neighbor, math.inf):
                    parents[neighbor] = current
                    costs[neighbor] = cost
                    if extra:
                        queue.append(neighbor)
                    else:
                        queue.appendleft(neighbor)
        if rid not in parents:
            raise ValueError(f"No geometric route from {main} to {rid}")
        current = rid
        while parents[current] is not None:
            parent = parents[current]
            required.add(tuple(sorted((current, parent))))
            current = parent
    return {
        "boundary": floorplan["boundary"],
        "rooms": rooms,
        "unrealized_rooms": unrealized,
        "walls": walls,
        "wall_height": wall_height,
        "wall_thickness": wall_thickness,
        "required_connections": [list(pair) for pair in sorted(required)],
        "main_room": main,
        "doors": [],
        "windows": [],
        "open_walls": [],
        "floor_objects": [],
        "wall_objects": [],
        "small_objects": [],
    }


def _validate_opening_shape(plan):
    if (not isinstance(plan, dict) or set(plan) != {"doors", "windows"}
            or not all(isinstance(plan[key], list) for key in ("doors", "windows"))):
        raise ValueError("Opening plan must contain doors and windows")


def _connection_type(wall, rooms):
    return "open" if len(wall["rooms"]) == 2 and all(
        str(rooms[rid].get("open_relation", "")).strip().lower() == "open" for rid in wall["rooms"]
    ) else "door"


def validate_openings(scene, plan, robot_radius, *, require_connected=True):
    _validate_opening_shape(plan)
    walls = {wall["id"]: wall for wall in scene["walls"]}
    room_map = {room["id"]: room for room in scene["rooms"]}
    connections = set()
    entrances = []
    intervals = {}
    for kind in ("doors", "windows"):
        for item in plan[kind]:
            wall = walls[item["wall_id"]]
            width = float(item["width_m"])
            offset = float(item["center_m"])
            height = float(item["height_m"])
            sill = float(item.get("sill_m", 0))
            is_open = kind == "doors" and item.get("connection_type") == "open"
            if not all(math.isfinite(x) for x in (width, offset, height, sill)):
                raise ValueError("Opening dimensions must be finite")
            if (
                width <= 0
                or offset - width / 2 < -1e-7
                or offset + width / 2 > wall["length_m"] + 1e-7
            ):
                raise ValueError(f"Opening does not fit wall: {item}")
            if (
                height <= 0
                or sill < 0
                or sill + height > scene["wall_height"] + 1e-7
            ):
                raise ValueError(f"Invalid opening height: {item}")
            if kind == "windows" and len(wall["rooms"]) != 1:
                raise ValueError("Windows must be on exterior walls")
            if kind == "doors":
                for room_id in wall["rooms"]:
                    if (
                        room_id in scene.get("core_access", {})
                        and wall["id"] not in scene["core_access"][room_id]["allowed_wall_ids"]
                    ):
                        raise ValueError(
                            "Stair access must connect to a real landing short-end wall"
                        )
                if (
                    item["connection_type"] not in {"door", "open"}
                    or sill != 0
                    or width < 2 * robot_radius + 0.1
                ):
                    raise ValueError("Invalid or impassable door/open connection")
                if len(wall["rooms"]) == 1:
                    entrances.extend(wall["rooms"])
                else:
                    expected = _connection_type(wall, room_map)
                    if item["connection_type"] != expected:
                        raise ValueError(f"Connection {wall['id']} {wall['rooms']} requires {expected}")
                    if is_open and not (
                        math.isclose(width, wall["length_m"], abs_tol=1e-7)
                        and math.isclose(height, scene["wall_height"], abs_tol=1e-7)
                    ):
                        raise ValueError(f"Open connection must span the complete wall: {wall['id']}")
                    connections.add(tuple(sorted(wall["rooms"])))
            rectangle = (offset - width / 2, offset + width / 2, sill, sill + height)
            for other in intervals.setdefault(wall["id"], []):
                if min(rectangle[1], other[1]) > max(rectangle[0], other[0]) and min(
                    rectangle[3], other[3]
                ) > max(rectangle[2], other[2]):
                    raise ValueError("Overlapping openings")
            intervals[wall["id"]].append(rectangle)
    if require_connected and not entrances and scene.get("floor_index", 1) == 1:
        raise ValueError("No exterior entrance")
    if entrances and scene.get("floor_index", 1) > 1:
        raise ValueError("Upper floors need vertical-core access, not exterior entrance doors")
    if require_connected and not {tuple(sorted(pair)) for pair in scene["required_connections"]} <= connections:
        raise ValueError("Door plan omits required geometric connections")


def repair_openings(scene, plan, robot_radius, report):
    """Fit openings, reserve door walls, then bridge missing connections locally."""
    _validate_opening_shape(plan)
    walls = {wall["id"]: wall for wall in scene["walls"]}
    rooms = {room["id"]: room for room in scene["rooms"]}
    result = {"doors": [], "windows": []}
    report.update(repairs=[], skipped=[])

    def add(kind, original):
        try:
            item = dict(original)
            wall = walls[item["wall_id"]]
            is_open = kind == "doors" and _connection_type(wall, rooms) == "open"
            if is_open:
                item.update(connection_type="open", width_m=wall["length_m"],
                            center_m=wall["length_m"] / 2, height_m=scene["wall_height"], sill_m=0)
            else:
                width, height = float(item["width_m"]), float(item["height_m"])
                offset, sill = float(item["center_m"]), float(item.get("sill_m", 0))
                if not all(math.isfinite(v) for v in (width, height, offset, sill)) or min(width, height) <= 0:
                    raise ValueError("Invalid opening dimensions")
                width, height = min(width, wall["length_m"]), min(height, scene["wall_height"])
                item.update(width_m=width, height_m=height,
                            center_m=min(max(offset, width / 2), wall["length_m"] - width / 2),
                            sill_m=0 if kind == "doors" else min(max(sill, 0), scene["wall_height"] - height))
                if kind == "doors":
                    item["connection_type"] = "door"
            if kind == "doors" and any(d["wall_id"] == wall["id"] for d in result["doors"]):
                raise ValueError("Door wall already assigned")
            if kind == "windows" and any(d["wall_id"] == wall["id"] for d in result["doors"]):
                raise ValueError("Window wall reserved by door/open connection")
            trial = {key: rows + ([item] if key == kind else []) for key, rows in result.items()}
            validate_openings(scene, trial, robot_radius, require_connected=False)
        except (ValueError, TypeError, KeyError) as exc:
            report["skipped"].append({"kind": kind, "item": original, "reason": str(exc)})
            return
        result[kind].append(item)
        if item != original:
            report["repairs"].append({"kind": kind, "before": original, "after": item})

    for item in plan["doors"]:
        add("doors", item)

    def connect(candidates, reason):
        for wall in sorted(candidates, key=lambda w: (-w["length_m"], w["id"])):
            before = len(result["doors"])
            add("doors", {"wall_id": wall["id"], "connection_type": "door", "width_m": .95,
                          "center_m": wall["length_m"] / 2, "height_m": min(2.1, scene["wall_height"])})
            if len(result["doors"]) > before:
                report["repairs"].append({"kind": "doors", "reason": reason, "after": result["doors"][-1]})
                return
        report["skipped"].append({"kind": "connection", "reason": reason + ": no fitting wall"})

    for wall in scene["walls"]:
        if _connection_type(wall, rooms) == "open" and not any(d["wall_id"] == wall["id"] for d in result["doors"]):
            connect([wall], "Open-open shared wall")
    for pair in scene["required_connections"]:
        if not any(sorted(walls[d["wall_id"]]["rooms"]) == sorted(pair) for d in result["doors"]):
            connect([w for w in scene["walls"] if sorted(w["rooms"]) == sorted(pair)],
                    "Missing connection " + "/".join(pair))
    if scene.get("floor_index", 1) == 1 and not any(len(walls[d["wall_id"]]["rooms"]) == 1 for d in result["doors"]):
        exterior = [w for w in scene["walls"] if len(w["rooms"]) == 1]
        main = [w for w in exterior if w["rooms"] == [scene["main_room"]]]
        connect(main or exterior, "Missing exterior entrance")
    for item in plan["windows"]:
        add("windows", item)
    try:
        validate_openings(scene, result, robot_radius)
    except ValueError as exc:
        report.update(passed=False, connection_error=str(exc))
    else:
        report["passed"] = True
    return result


def plan_openings(scene, llm, path, robot_radius):
    payload = {
        key: scene[key]
        for key in ("rooms", "walls", "wall_height", "required_connections", "main_room")
    }
    payload["floor_index"] = scene.get("floor_index", 1)
    payload["core_access"] = scene.get("core_access", {})
    prompt = """Follow the MANSION architecture pipeline: plan doors/open connections from actual shared walls,
then windows only on exterior walls. Every required_connections pair needs a door/open connection.
Include an exterior entrance into main_room ONLY on floor_index=1. Upper floors enter via their vertical core;
do not create exterior entrance doors upstairs. Maintain privacy for restrooms/bedrooms.
Use open connections ONLY when BOTH adjacent rooms have open_relation=open.
If either room is enclosed (door), preserve its wall and use a door, including restrooms and stairs.
A wall is shared once, not duplicated.
Open-plan connections remove the complete shared wall: width_m=wall length, center_m=length/2, height_m=wall height.
Stair doors must use allowed_wall_ids in core_access, at the same landing end on every floor.
Use only listed wall IDs. center_m is distance along the segment from its first endpoint.
Return ONLY JSON: {"doors":[{"wall_id":"...","connection_type":"door","width_m":0.95,
"center_m":2,"height_m":2.1}],"windows":[{"wall_id":"...","width_m":1.2,"center_m":2,
"height_m":1.2,"sill_m":0.9}]}. connection_type must be "door" or "open".
Openings may span the full wall width and height. Avoid overlaps. Do not put windows on walls used for doors.
Windows are expected for occupied rooms with available exterior walls; skip them when none fit.
Door widths must exceed robot diameter plus .1 m. Room/wall input:\n"""
    import json

    report = {"source": "LLM"}
    try:
        plan = ask_json(llm, prompt + json.dumps(payload, ensure_ascii=False), path, _validate_opening_shape)
    except ValueError as exc:
        report.update(source="GEOMETRY_FALLBACK", planning_error=str(exc))
        plan = {"doors": [], "windows": []}
        message("门窗响应无效，按 MANSION 使用几何连接回退")
    plan = repair_openings(scene, plan, robot_radius, report)
    scene["openings_validation"] = report
    save_json(Path(path).with_suffix(".applied.json"), plan)
    save_json(Path(path).with_suffix(".validation.json"), report)
    if not report["passed"]:
        message("部分门连接无法生成，保留未连通报告并继续：" + report["connection_error"])
    wall_map = {wall["id"]: wall for wall in scene["walls"]}
    for kind in ("doors", "windows"):
        for index, item in enumerate(plan[kind]):
            wall = wall_map[item["wall_id"]]
            line = LineString(wall["segment"])
            position = line.interpolate(item["center_m"])
            result = {
                **item,
                "id": f"{kind}_{index}",
                "rooms": wall["rooms"],
                "center_xy_m": list(position.coords[0]),
            }
            scene[kind].append(result)
            wall["openings"].append({**result, "kind": kind})
    return scene


def room_door_areas(scene, room_id, *, depth=None):
    room = next(r for r in scene["rooms"] if r["id"] == room_id)
    polygon = Polygon(room["vertices"], room.get("holes", []))
    walls = {wall["id"]: wall for wall in scene["walls"]}
    result = []
    for door in scene["doors"]:
        if room_id not in door["rooms"]:
            continue
        line = LineString(walls[door["wall_id"]]["segment"])
        midpoint = Point(door["center_xy_m"])
        # Door reserve includes actual width and an approach strip on both sides.
        from shapely.ops import substring

        opening = substring(
            line, door["center_m"] - door["width_m"] / 2, door["center_m"] + door["width_m"] / 2
        )
        reserve_depth = depth if depth is not None else (.5 if door["connection_type"] == "open" else 1.0)
        reserve = opening.buffer(reserve_depth, cap_style="flat").intersection(polygon)
        # Clipping a concave room can also produce boundary-only lines or points.
        pending, areas = [reserve], []
        while pending:
            part = pending.pop()
            if part.geom_type == "Polygon" and part.area > 0:
                areas.append(part)
            elif part.geom_type in {"MultiPolygon", "GeometryCollection"}:
                pending.extend(reversed(part.geoms))
        if not areas:
            raise ValueError(f"No usable door reserve in room {room_id} for door {door['id']}")
        for area in areas:
            result.append(
                {
                    "id": door["id"],
                    "polygon": list(area.exterior.coords),
                    "center": list(midpoint.coords[0]),
                }
            )
    return result
