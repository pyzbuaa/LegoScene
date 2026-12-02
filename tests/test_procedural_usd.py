import json

import pytest

from legoscene.assets.config import SceneConfig
from legoscene.pipeline.state import PipelineState, Resources, make_config
from legoscene.procedural.models import ProceduralConfig
from legoscene.scene import pipeline
from legoscene.scene.structure import build_structure
from legoscene.scene.usd import export_scene, validate_procedural_export


@pytest.fixture
def state(tmp_path):
    pytest.importorskip("pxr")
    polygon = [[0, 0], [10, 0], [10, 8], [0, 8]]
    scene = build_structure({"boundary": {"polygon": polygon}, "edges": [],
                             "nodes": [{"id": "main", "type": "main", "polygon": polygon}]},
                            wall_height=2.75, wall_thickness=.12)
    scene.update(floor_index=1, elevation_m=0, floor_height_m=3)
    wall = next(w for w in scene["walls"] if all(p[0] == 0 for p in w["segment"]))
    door = {"id": "entry", "wall_id": wall["id"], "rooms": ["main"], "width_m": 1,
            "height_m": 2.1, "center_m": 4, "center_xy_m": [0, 4], "connection_type": "door"}
    scene["doors"] = [door]
    wall["openings"] = [{**door, "kind": "doors"}]
    config = SceneConfig(procedural=ProceduralConfig(seed=42, objects=[
        {"id": "desk", "type": "table", "parameters": {"clear_height_m": {"range": [.3, .5]}},
         "placement": {"room_id": "main", "position_xy_m": [3, 3]}},
        {"id": "platform", "type": "box", "placement": {"room_id": "main", "position_xy_m": [6, 3]}},
        {"id": "threshold", "type": "threshold", "placement": {"room_id": "main", "door_id": "entry"}},
    ]))

    class LLM:
        def chat(self, messages):
            prompt = messages[0]["content"][0]["text"]
            assert "Descriptions:\n" in prompt, "Procedural objects must not require LLM planning"
            keys = json.loads(prompt.split("Descriptions:\n", 1)[1])
            materials = {"floor": {"color": [.5, .4, .3], "roughness": .6},
                         "wall": {"color": [.9, .9, .9], "roughness": .8}}
            return json.dumps({**materials, "room_materials": {key: materials for key in keys}})

    return PipelineState(make_config("test"), portable={"run_dir": str(tmp_path), "scenes": [scene]},
                         resources=Resources(scene_config=config, llm=LLM()))


def build(state):
    pipeline.select_scene_objects(state)
    pipeline.layout_scene_objects(state)
    pipeline.export_scene_node(state)
    from pxr import Usd
    return Usd.Stage.Open(state.portable["scene_usd"])


def test_pipeline_saves_sampled_parameters_pose_and_actual_hollow_table(state, tmp_path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = build(state)
    metadata = json.loads((tmp_path / "procedural_objects.json").read_text())
    table = metadata["objects"][0]
    assert metadata["seed"] == 42 and .3 <= table["parameters"]["clear_height_m"] <= .5
    assert table["position_m"] == [3, 3, 0] and table["passages"]
    root = stage.GetPrimAtPath("/World/Floor_1/Procedural/desk")
    colliders = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(colliders) == 5 and not root.HasAPI(UsdPhysics.CollisionAPI)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    # Sample a line through the actual USD table, below the desktop and between the legs.
    for y in (2, 2.4, 3, 3.6, 4):
        assert not any(cache.ComputeWorldBound(prim).ComputeAlignedBox().Contains(Gf.Vec3d(3, y, .2))
                       for prim in colliders)
    report = json.loads((tmp_path / "scene.validation.json").read_text())
    assert report["passed"] and report["procedural"]["part_count"] == 7
    assert not report["procedural"]["robot_traversal_verified"]
    assert json.loads((tmp_path / "procedural_validation.json").read_text())["passed"]
    layout = json.loads((tmp_path / "layout_validation.json").read_text())[0]
    assert layout["procedural_object_count"] == 3 and not layout["robot_traversal_verified"]


def test_usd_preserves_arbitrary_yaw_and_upper_floor_elevation(state, tmp_path):
    from pxr import Usd

    scene = state.portable["scenes"][0]
    upper = json.loads(json.dumps(scene))
    upper.update(floor_index=2, elevation_m=3)
    state.portable["scenes"].append(upper)
    for spec in state.resources.scene_config.procedural.objects:
        spec.placement.floor = 2
        if spec.placement.door_id is None:
            spec.placement.yaw_deg = 37
    pipeline.select_scene_objects(state)
    pipeline.layout_scene_objects(state)
    materials = {"floor": {"color": [.5, .4, .3], "roughness": .6},
                 "wall": {"color": [.9, .9, .9], "roughness": .8}}
    path = export_scene(state.portable["scenes"], None, state.resources.scene_config.geometry,
                        tmp_path / "upper-floor.usda", materials)
    stage = Usd.Stage.Open(path)
    assert stage.GetPrimAtPath("/World/Floor_2/Procedural/desk/top")
    report = validate_procedural_export(stage, state.portable["scenes"])
    assert report["passed"] and report["object_count"] == 3


@pytest.mark.parametrize("damage", ["missing_leg", "whole_bbox_collision", "disabled_collision", "wrong_pose"])
def test_usd_validation_rejects_broken_parts_and_collisions(state, damage):
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = build(state)
    root = stage.GetPrimAtPath("/World/Floor_1/Procedural/desk")
    leg = stage.GetPrimAtPath(str(root.GetPath()) + "/leg_1")
    if damage == "missing_leg":
        stage.RemovePrim(leg.GetPath())
    elif damage == "whole_bbox_collision":
        UsdPhysics.CollisionAPI.Apply(root)
    elif damage == "disabled_collision":
        UsdPhysics.CollisionAPI(leg).CreateCollisionEnabledAttr(False)
    else:
        UsdGeom.Xformable(root).GetOrderedXformOps()[0].Set(Gf.Vec3d(9, 9, 0))
    report = validate_procedural_export(stage, state.portable["scenes"])
    assert not report["passed"] and report["errors"]


def test_invalid_placement_stops_before_usd_and_saves_reason(state, tmp_path):
    state.resources.scene_config.procedural.objects[0].placement.position_xy_m = (.1, .1)
    pipeline.select_scene_objects(state)
    with pytest.raises(ValueError, match="Procedural placement failed"):
        pipeline.layout_scene_objects(state)
    report = json.loads((tmp_path / "procedural_validation.json").read_text())
    assert not report["passed"] and any("wall" in reason for reason in report["errors"])
    assert not (tmp_path / "scene.usda").exists()
