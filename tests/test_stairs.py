"""Stair-only core planning, actual inter-floor geometry and saved-stage reuse."""

import copy
import json
from types import SimpleNamespace

import pytest
from shapely.geometry import Polygon

from legoscene.assets.config import GeometryConfig, SceneConfig
from legoscene.pipeline.state import PipelineState, Resources, make_config
from legoscene.scene.pipeline import prepare_structures, prepare_stairs, export_scene_node
from legoscene.scene.vertical import stair_dimensions, plan_stair_access, build_vertical_geometry


def plan(rotated=False, size=(3, 5)):
    w, h = size
    nodes = [{"id": "stair_1", "type": "stair", "polygon": [[0,0],[w,0],[w,h],[0,h]]},
             {"id": "main", "type": "main", "polygon": [[w,0],[10,0],[10,10],[0,10],[0,h],[w,h]]}]
    if rotated:
        for n in nodes:
            n["polygon"] = [[y,x] for x,y in n["polygon"]]
    return {"boundary": {"polygon": [[0,0],[10,0],[10,10],[0,10]]}, "nodes": nodes,
            "edges": [{"source": "main", "target": "stair_1", "kind": "access"}]}


def state_for(tmp_path, floors=2, rotated=False, size=(3,5)):
    paths = {}
    for i in range(1,floors+1):
        folder = tmp_path/f"floor_{i}"
        folder.mkdir(parents=True)
        path = folder/"floorplan.json"
        path.write_text(json.dumps(plan(rotated, size)))
        paths[i] = str(path)
    program = tmp_path/"building_program.json"
    program.write_text(json.dumps({"floor_height_m":3.2, "floors":[{"index":i} for i in paths]}))
    calls = []
    def chat(messages):
        calls.append(messages[0]["content"])
        if "designing the connections" in calls[-1]:
            return "main | stair_1 | doorframe | double | N/A"
        assert "designing the windows" in calls[-1]
        return ""
    return PipelineState(make_config("office", floors=floors, empty_building=True),
        {"run_dir":str(tmp_path), "program_json":str(program), "requirement":"office", "floorplan_jsons":paths},
        Resources(llm=SimpleNamespace(chat=chat), scene_config=SceneConfig())), calls


@pytest.mark.parametrize("height", [2.7,3.2,3.25,4.0])
def test_dimensions_derive_from_height_and_parameters(height):
    settings = GeometryConfig()
    d = stair_dimensions(height,settings)
    assert d["risers"]%2 == 0
    assert d["risers"]*d["rise_m"] == pytest.approx(height)
    assert d["rise_m"] <= settings.stair_max_rise_m
    assert d["core_width_m"] >= d["width_m"]+settings.wall_thickness_m+.02
    assert d["core_length_m"] >= d["length_m"]+settings.wall_thickness_m+.02
    assert d["core_width_m"] == 3


def test_bare_stair_opening_clearance_does_not_subtract_a_frame():
    settings = GeometryConfig(door_double_width_m=1., door_height_m=2.)
    assert stair_dimensions(3.2, settings)["width_m"] == 2.1


@pytest.mark.parametrize("rotated", [False,True])
def test_common_access_is_on_an_interior_short_end(rotated):
    access = plan_stair_access({1:plan(rotated),2:plan(rotated)},3.2,GeometryConfig())
    assert access[1] == access[2]
    expected = [[5.,0.],[5.,3.]] if rotated else [[0.,5.],[3.,5.]]
    assert access[1]["stair_1"]["segment"] == expected
    assert access[1]["stair_1"]["neighbor"] == "main"


@pytest.mark.parametrize("rotated", [False,True])
def test_collinear_raster_vertices_do_not_split_a_single_owner_entrance(rotated):
    original = plan(rotated)
    raster = copy.deepcopy(original)
    for node in raster["nodes"]:
        vertices = node["polygon"]
        points = []
        for a,b in zip(vertices,vertices[1:]+vertices[:1]):
            steps = int(max(abs(b[0]-a[0]),abs(b[1]-a[1])))
            points.extend([[a[0]+(b[0]-a[0])*i/steps,a[1]+(b[1]-a[1])*i/steps] for i in range(steps)])
        node["polygon"] = points
    expected = plan_stair_access({1:original,2:original},3.2,GeometryConfig())
    assert plan_stair_access({1:raster,2:raster},3.2,GeometryConfig()) == expected
    assert plan_stair_access({1:original,2:raster},3.2,GeometryConfig()) == expected


@pytest.mark.parametrize("case", ["different_owners","disconnected_same_owner"])
def test_adjacent_room_contacts_and_disconnected_contacts_do_not_merge(case):
    floor = plan()
    if case == "different_owners":
        floor["nodes"][1]["polygon"] = [[3,0],[10,0],[10,10],[1.5,10],[1.5,5],[2,5],[3,5]]
        floor["nodes"].append({"id":"side","type":"Entities", "polygon":[[0,5],[1,5],[1.5,5],[1.5,10],[0,10]]})
    else:
        floor["nodes"][1]["polygon"] = [[3,0],[10,0],[10,10],[0,10],[0,5],[1.2,5],[1.2,6],[1.8,6],[1.8,5],[3,5]]
        floor["nodes"].append({"id":"side","type":"Entities", "polygon":[[1.2,5],[1.8,5],[1.8,6],[1.2,6]]})
    with pytest.raises(ValueError,match="No common short-end landing access"):
        plan_stair_access({1:floor,2:floor},3.2,GeometryConfig())


def test_notched_office_run_160239_has_three_metre_platform_contact():
    # The reported run's core and hub geometry, retaining the raster vertices
    # that split its usable entrance into three one-metre overlay segments.
    floor = {"nodes":[
        {"id":"stair","type":"stair","polygon":[[0,13],[5,13],[5,16],[0,16]]},
        {"id":"reception_hub","type":"main","polygon":[[5,0],[4,0],[4,4],[7,4],[7,10],
            [4,10],[4,12],[0,12],[0,13],[5,13],[5,14],[5,15],[5,16],[10,16],[10,0]]}]}
    access=plan_stair_access({1:floor,2:floor},3.,GeometryConfig())
    assert access[1]==access[2]
    assert access[1]["stair"]["neighbor"]=="reception_hub"
    assert access[1]["stair"]["segment"]==[[5.,13.],[5.,16.]]


@pytest.mark.parametrize("case", ["small","misaligned","missing","elevator","blocked_end"])
def test_bad_saved_floorplans_are_not_silently_repaired(case):
    a,b = plan(),plan()
    if case == "small": a=b=plan(size=(2,2))
    if case == "misaligned": b["nodes"][0]["polygon"][2][0] += .1
    if case == "missing": b["nodes"].pop(0)
    if case == "elevator": b["nodes"][0]["type"] = "elevator"
    if case == "blocked_end":
        b["nodes"][1]["polygon"] = [[3,0],[10,0],[10,10],[3,10]]
    with pytest.raises(ValueError):
        plan_stair_access({1:a,2:b},3.2,GeometryConfig())


@pytest.mark.parametrize("floors,rotated", [(2,False),(3,False),(2,True)])
def test_full_structure_stairs_and_actual_usd(tmp_path,floors,rotated):
    pytest.importorskip("pxr")
    from pxr import Usd,UsdPhysics
    from legoscene.scene.usd import validate_stair_export
    state,calls = state_for(tmp_path,floors,rotated)
    prepare_structures(state)
    assert all(r["status"]=="ok" for r in state.portable["structure_results"].values())
    for scene in state.portable["scenes"]:
        door = next(d for d in scene["doors"] if "stair_1" in d["rooms"])
        assert door["center_xy_m"] == ([5.,1.5] if rotated else [1.5,5.])
    prepare_stairs(state)
    first = copy.deepcopy([s["stairs_geometry"] for s in state.portable["scenes"]])
    prepare_stairs(state)
    assert first == [s["stairs_geometry"] for s in state.portable["scenes"]]
    assert not state.portable["scenes"][-1]["stairs_geometry"]
    for scene in state.portable["scenes"][:-1]:
        report = scene["vertical_validation"][0]
        assert report["passed"] and report["rise_m"] <= .18
        treads = [p for p in scene["stairs_geometry"] if p["kind"]=="tread"]
        assert len(treads)==report["risers"]-2
        assert all(p["dimensions"][1]==.28 for p in treads)
        from legoscene.scene.layout import footprint
        landing = next(p for p in scene["stairs_geometry"] if p["name"]=="stair_1_upper_landing")
        surface = footprint(landing["dimensions"],landing["center"][:2],landing["yaw_deg"])
        upper = state.portable["scenes"][scene["floor_index"]]
        main = next(r for r in upper["rooms"] if r["id"]=="main")
        assert surface.boundary.intersection(Polygon(main["vertices"]).boundary).length >= 2.
        assert landing["center"][2]+landing["dimensions"][2]/2 == pytest.approx(upper["elevation_m"])
        assert (tmp_path/f"floor_{scene['floor_index']}/stairs.json").is_file()
    export_scene_node(state)
    assert len(calls)==floors*2
    report = json.loads((tmp_path/"scene.validation.json").read_text())
    assert report["passed"] and report["stairs"]["passed"]
    stage = Usd.Stage.Open(state.portable["scene_usd"])
    parts = [(s,p) for s in state.portable["scenes"] for p in s["stairs_geometry"]]
    assert report["stairs"]["part_count"]==len(parts)>0
    scene,part = parts[0]
    path = f"/World/Floor_{scene['floor_index']}/Stairs/{part['name']}"
    UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Set(False)
    assert not validate_stair_export(stage,state.portable["scenes"])["passed"]


def test_resume_stairs_reuses_completed_layout_without_llm(tmp_path,monkeypatch):
    from legoscene.scene import pipeline
    state,_ = state_for(tmp_path)
    prepare_structures(state)
    for scene in state.portable["scenes"]:
        index=scene["floor_index"]
        native=json.loads((tmp_path/f"floor_{index}/structure.json").read_text())
        native.update(object_selection_plan={r["id"]:{} for r in native["rooms"]},
            selected_objects={r["id"]:{"floor":[],"wall":[]} for r in native["rooms"]})
        (tmp_path/f"floor_{index}/scene_selected.json").write_text(json.dumps(native))
        scene.update(floor_layout_source="MANSION", selected_objects=[], object_selection_plan={})
        (tmp_path/f"floor_{index}/scene.json").write_text(json.dumps(scene))
    for stage in ("objects","floor"):
        (tmp_path/f"{stage}_summary.json").write_text(json.dumps({str(i):{"status":"ok"} for i in (1,2)}))
    (tmp_path/"stairs_summary.json").write_text(json.dumps({"building":{"status":"error","error":"prior failure"}}))
    config_path=tmp_path/"config.json"
    config_path.write_text("{}")
    cfg=make_config("office",floors=2,scene_config_path=str(config_path))
    def forbidden(*args): pytest.fail("Completed layout must not request LLM work")
    monkeypatch.setattr(pipeline,"OpenAIWrapper",lambda path:SimpleNamespace(chat=forbidden))
    monkeypatch.setattr(pipeline,"load_asset_catalog",lambda path:SimpleNamespace(records={}))
    resumed=pipeline.resume_scene(cfg,tmp_path,until="stairs")
    assert all(r["status"]=="ok" for r in resumed.portable["stairs_results"].values())
    assert (tmp_path/"floor_1/stairs.json").is_file()
    assert not (tmp_path/"scene.usda").exists()


def test_core_cleanup_keeps_ordinary_room_objects(tmp_path):
    state,_=state_for(tmp_path)
    prepare_structures(state)
    for scene in state.portable["scenes"]:
        objects=[{"roomId":room,"object_name":room+"_chair"} for room in ("main","stair_1")]
        scene.update(floor_objects=objects,wall_objects=objects,small_objects=objects,selected_objects=objects,
                     object_selection_plan={"main":{"chair":{}},"stair_1":{"chair":{}}})
    prepare_stairs(state)
    for scene in state.portable["scenes"]:
        assert all(o["roomId"]=="main" for key in ("floor_objects","wall_objects","small_objects","selected_objects") for o in scene[key])
        assert scene["object_selection_plan"]=={"main":{"chair":{}}}


def test_single_floor_has_no_interfloor_flights(tmp_path):
    state,_=state_for(tmp_path,1)
    prepare_structures(state)
    prepare_stairs(state)
    assert state.portable["scenes"][0]["stairs_geometry"]==[]


def test_legacy_small_core_failure_is_saved_without_modifying_floorplans(tmp_path):
    state,calls=state_for(tmp_path,size=(2,2))
    before=(tmp_path/"floor_1/floorplan.json").read_bytes()
    with pytest.raises(ValueError,match="Regenerate the floorplan"):
        prepare_structures(state)
    assert not calls
    assert (tmp_path/"floor_1/floorplan.json").read_bytes()==before
    report=json.loads((tmp_path/"stairs_summary.json").read_text())
    assert report["building"]["status"]=="error"


def test_invalid_guard_geometry_fails_before_export(tmp_path):
    state,_=state_for(tmp_path)
    prepare_structures(state)
    state.resources.scene_config.geometry.stair_guard_height_m=4.
    with pytest.raises(ValueError,match="Invalid stair component"):
        prepare_stairs(state)
    assert "stairs_results" not in state.portable
    assert json.loads((tmp_path/"stairs_summary.json").read_text())["building"]["status"]=="error"
    assert not (tmp_path/"floor_1/stairs.json").exists()
