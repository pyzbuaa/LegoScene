import ast
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from legoscene.scene.layout import navigable


@pytest.mark.parametrize("case", ["no_doors", "ordinary_door", "component_fallback", "blocked_exit"])
def test_reachability_matches_reference_mansion(case):
    root = Path(os.getenv("MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")))
    path = root / "generation/floor_objects.py"
    if not path.is_file():
        pytest.skip("MANSION reference checkout is not available")
    method = next(n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n, ast.FunctionDef) and n.name == "_passes_reachability")
    scope = {"Point": Point, "Polygon": Polygon, "unary_union": unary_union}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    doors = [] if case == "no_doors" else [box(0, 1.5, 1, 2.5)]
    objects = []
    if case == "component_fallback":
        doors = [box(0, 1.5, .1, 2.5)]
        objects = [{"object_name": "barrier", "footprint_m": list(box(0, 0, 2.2, 4).exterior.coords)}]
    if case == "blocked_exit":
        doors.append(box(3, 1.5, 4, 2.5))
        objects = [{"object_name": "barrier", "footprint_m": list(box(1.8, 0, 2.2, 4).exterior.coords)}]
    initial = {f"door-{i}": [[p.centroid.x * 100, p.centroid.y * 100], 0,
                              (np.array(p.exterior.coords) * 100).tolist(), 1] for i, p in enumerate(doors)}
    solution = {o["object_name"]: [None, 0, (np.array(o["footprint_m"]) * 100).tolist(), 0] for o in objects}
    expected = scope["_passes_reachability"](SimpleNamespace(), box(0, 0, 400, 400), solution, initial)
    portals = [{"id": f"door-{i}", "polygon": list(p.exterior.coords)} for i, p in enumerate(doors)]
    assert navigable(box(0, 0, 4, 4), objects, portals, radius=.225, wall_margin=0) == expected


def test_stair_access_is_one_shared_landing_end_across_floors():
    from legoscene.scene.vertical import align_core_access
    scenes = []
    for floor in (1, 2):
        scenes.append({"rooms": [{"id": "stair", "type": "stair", "vertices": [[0, 0], [5, 0], [5, 3], [0, 3]]}],
                       "core_access": {"stair": {"allowed_wall_ids": ["left", "right"]}},
                       "walls": [{"id": "left", "segment": [[0, 0], [0, 3]], "length_m": 3, "rooms": ["hub", "stair"]},
                                 {"id": "right", "segment": [[5, 0], [5, 3]], "length_m": 3, "rooms": ["office", "stair"]}],
                       "required_connections": [["hub", "stair"], ["office", "stair"]]})
    align_core_access(scenes)
    for scene in scenes:
        assert len(scene["core_access"]["stair"]["allowed_wall_ids"]) == 1
        assert len(scene["required_connections"]) == 1
    assert scenes[0]["core_access"]["stair"]["landing_coordinate"] == scenes[1]["core_access"]["stair"]["landing_coordinate"]
