import ast
import json
import os
from pathlib import Path

import pytest

from legoscene.planning import cutting


def topology_for(nodes, edges):
    return {
        "nodes": [{"id": nid, "type": kind} for nid, kind in nodes],
        "edges": [{"source": source, "target": target, "kind": "adjacent"} for source, target in edges],
    }


CASES = [
    topology_for([("hub", "main"), ("room", "Entities"), ("stair", "stair")], [("hub", "room"), ("hub", "stair")]),
    topology_for([("hub", "main"), ("zone", "area"), ("a", "Entities"), ("b", "Entities")], [("hub", "zone"), ("zone", "a"), ("zone", "b")]),
    topology_for([("hub", "main"), ("bedroom", "Entities"), ("bathroom", "Entities")], [("hub", "bedroom"), ("bedroom", "bathroom")]),
    topology_for([("hub", "main"), ("room", "Entities"), ("invalid_zone", "area")], [("hub", "room"), ("room", "invalid_zone")]),
    topology_for([("hub", "main"), ("isolated", "Entities")], []),
    {"nodes": [], "edges": []},
]


@pytest.mark.parametrize("topology", CASES)
def test_cut_plan_matches_mansion(tmp_path, topology):
    root = Path(os.getenv("MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")))
    source = root / "pipeline/nodes/portable_cutting.py"
    if not source.exists():
        pytest.skip("MANSION reference checkout is not available")
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_cut_sequence_from_topology")
    namespace = dict(vars(cutting))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    path = tmp_path / "topology.json"
    path.write_text(json.dumps(topology))
    assert cutting._build_cut_sequence_from_topology(str(path)) == namespace[function.name](str(path))


def test_area_partition_and_entity_remainder(tmp_path):
    for index, topology in enumerate(CASES[1:3]):
        path = tmp_path / f"topology_{index}.json"
        path.write_text(json.dumps(topology))
        rounds = cutting._build_cut_sequence_from_topology(str(path))["rounds"]
        assert [r["depth"] for r in rounds] == [1, 2]
        if index == 0:
            assert rounds[1]["children_room_ids"] == ["a", "b"]
        else:
            assert rounds[1]["children_room_ids"] == ["bathroom", "bedroom"]


def test_missing_or_malformed_topology(tmp_path):
    assert cutting._build_cut_sequence_from_topology(str(tmp_path / "missing.json")) is None
    path = tmp_path / "invalid.json"
    path.write_text("not JSON")
    assert cutting._build_cut_sequence_from_topology(str(path)) is None
