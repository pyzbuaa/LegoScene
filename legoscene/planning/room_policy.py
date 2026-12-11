"""Exclude washrooms before floor space is partitioned."""

import re


NO_WASHROOMS = (
    "Do not create bathrooms, restrooms, washrooms, toilets, lavatories, WC rooms, or powder rooms. "
    "Omit these rooms even if mentioned in the input requirement. Use the floor area for the remaining rooms."
)


def is_washroom(room):
    text = " ".join(str(room.get(key, "")) for key in ("id", "name", "type", "roomType")).casefold()
    text = text.replace("_", " ").replace("-", " ")
    return any(name in text for name in (
        "restroom", "rest room", "bathroom", "bath room", "washroom", "wash room", "toilet",
        "lavatory", "lavatories", "powder room", "洗手间", "卫生间", "厕所", "盥洗室", "浴室",
    )) or re.search(r"\bwc\b", text) is not None


def exclude_washrooms(program):
    for floor in program.get("floors", []):
        if "rooms" not in floor:
            continue
        rooms = floor["rooms"]
        floor["rooms"] = [room for room in rooms if not is_washroom(room)]
        if len(floor["rooms"]) != len(rooms):
            floor.pop("area_summary", None)  # The original totals include the removed rooms.
    return program


def exclude_washroom_topology(topology):
    excluded = {node["id"] for node in topology["nodes"] if is_washroom(node)}
    topology["nodes"] = [node for node in topology["nodes"] if node["id"] not in excluded]
    topology["edges"] = [edge for edge in topology["edges"]
                         if edge.get("source") not in excluded and edge.get("target") not in excluded]
    return topology
