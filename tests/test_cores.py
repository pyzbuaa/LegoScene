import ast
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import Polygon

from legoscene.planning import cores


@pytest.mark.parametrize("enable_snap", [False, True])
def test_core_validation_computes_rectangular_size(enable_snap):
    polygon = Polygon([[0,0],[10,0],[10,10],[0,10]])
    program = {"floor_height_m":3.25,"vertical_connectivity":{"cores":[
        {"type":"stair","x":[2,0],"y":[2,0]}]}}
    result = cores.validate_cores(program, polygon, enable_snap=enable_snap)
    rect = result[0]
    assert sorted([rect["x"][1]-rect["x"][0],rect["y"][1]-rect["y"][0]]) == [3,5]
    assert polygon.covers(Polygon([[rect["x"][0],rect["y"][0]],[rect["x"][1],rect["y"][0]],
                                  [rect["x"][1],rect["y"][1]],[rect["x"][0],rect["y"][1]]]))
    assert program["vertical_connectivity"]["stair_requirements"]["rise_m"] <= .18


def test_invalid_proposal_is_fitted_without_llm_repair():
    polygon = Polygon([[0,0],[10,0],[10,10],[0,10]])
    def forbidden(*args,**kwargs): pytest.fail("Computed stair fitting should not call LLM repair")
    program={"floors":[{},{}],"vertical_connectivity":{"cores":[{"type":"stair","x":[20,22],"y":[20,22]}]}}
    result=cores.validate_cores(program,polygon,llm=SimpleNamespace(chat=forbidden))
    assert len(result)==1 and max(result[0]["x"]+result[0]["y"])<=10


def test_small_boundary_fails_instead_of_retaining_invalid_core():
    with pytest.raises(ValueError,match="No space for computed stair core"):
        cores.validate_cores({"floors":[{},{}]},Polygon([[0,0],[2,0],[2,2],[0,2]]))


def test_elevator_proposals_are_replaced_by_stair_only_planning():
    program={"floors":[{},{}],"vertical_connectivity":{"method":"elevator","cores":[
        {"type":"elevator","x":[0,2],"y":[0,2]}]}}
    result=cores.validate_cores(program,Polygon([[0,0],[10,0],[10,10],[0,10]]))
    assert [c["type"] for c in result]==["stair"]
    assert program["vertical_connectivity"]["method"]=="stair"


@pytest.mark.parametrize("x", [[float("nan"),2],[0],None])
def test_invalid_stair_hint_is_rejected(x):
    with pytest.raises(ValueError,match="Stair location hint"):
        cores.validate_cores({"vertical_connectivity":{"cores":[{"type":"stair","x":x,"y":[0,2]}]}},
                             Polygon([[0,0],[10,0],[10,10],[0,10]]))


def test_core_geometry_matches_mansion():
    root = Path(os.getenv(
        "MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")
    ))
    path = root / "generation/core_validator.py"
    if not path.exists():
        pytest.skip("MANSION reference checkout is not available")
    names = {"area_of", "_remove_collinear", "to_layout_nodes"}
    functions = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    tree = ast.Module(body=functions, type_ignores=[])
    namespace = dict(vars(cores))
    exec(compile(tree, "mansion_reference_geometry", "exec"), namespace)
    polygon = Polygon([[0, 0], [10, 0], [10, 10], [0, 10]])
    vertical = [
        {"type": "stair", "x": [0, 2], "y": [0, 2]},
        {"type": "stair", "x": [4, 6], "y": [4, 6]},
    ]
    expected = namespace["to_layout_nodes"](polygon, copy.deepcopy(vertical))
    assert cores.to_layout_nodes(polygon, vertical) == expected
    assert expected["nodes"]["main"]["area"] == 92
    assert len(expected["nodes"]["main"]["holes"]) == 1


def test_core_run_preserves_notched_boundary_and_saves_requirements(tmp_path):
    boundary = [[0,0],[16,0],[16,16],[0,16],[0,12],[4,12],[4,4],[0,4]]
    layout,program=tmp_path/"layout.json",tmp_path/"program.json"
    layout.write_text(json.dumps({"nodes":{"main":{"polygon":boundary}}}))
    program.write_text(json.dumps({"floor_height_m":3.25,"floors":[{},{}],
        "vertical_connectivity":{"cores":[{"type":"stair","x":[0,3],"y":[0,5]}]}}))
    result=cores.run(str(program),str(layout),str(tmp_path/"actual"),single_output=True)
    saved=json.loads(Path(result["floor_polygon_json"]).read_text())
    assert saved["boundary"]["polygon"]==boundary
    assert Polygon(saved["nodes"]["stair"]["polygon"]).area==15
    assert Polygon(boundary).covers(Polygon(saved["nodes"]["stair"]["polygon"]))
    assert json.loads(program.read_text())["vertical_connectivity"]["stair_requirements"]["core_width_m"]==3
