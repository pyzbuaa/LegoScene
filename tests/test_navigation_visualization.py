import copy
import json
import math

import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from legoscene.assets.artvip import file_hash
from legoscene.navigation.config import NavigationConfig
from legoscene.navigation.visualization import ROOT, visualize_tasks
from legoscene.scene.common import save_json


@pytest.fixture
def tasks(tmp_path):
    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    for floor in (1, 2):
        stage.DefinePrim(f"/World/Floor_{floor}")
        UsdGeom.Cube.Define(stage, f"/World/Floor_{floor}/Structure/Room_0/Ceiling")
        UsdGeom.Cube.Define(stage, f"/World/Floor_{floor}/Structure/SlabEdges/Top_0")
    stage.GetRootLayer().Save()
    agent = NavigationConfig(agent={"id": "dog", "collision_proxy": {"radius_m": .18, "height_m": .3}})
    navigation = tmp_path / "navigation"
    navigation.mkdir()
    layers = {str(source): file_hash(source)}
    save_json(navigation / "metadata.json", {
        "scene_usd": str(source), "usd_layer_sha256": layers, "floor_index": 2,
        "origin_xy_m": [-2, -2], "shape": [8, 8], "resolution_m": .5, "elevation_m": 3,
    })
    directory = tmp_path / "tasks"
    directory.mkdir()
    save_json(directory / "sampling_report.json", {
        "schema_version": "legoscene.navigation_tasks.v2", "navigation_directory": str(navigation),
        "input_sha256": {**layers, str(navigation / "metadata.json"): file_hash(navigation / "metadata.json")},
        "agent_config": agent.model_dump(),
    })
    states = [[0, 0, 3, math.radians(179)], [0, 0, 3, math.radians(-166)],
              [-.24, -.06, 3, math.radians(-166)], [-.24, -.06, 3, math.radians(-166)]]
    episode = {"episode_id": "one", "floor_index": 2, "agent_config_sha256": agent.identity(),
               "target_prim_path": "/World/Floor_2/Target", "reference_states": states, "actions": [2, 1, 0]}
    (directory / "episodes.jsonl").write_text(json.dumps(episode) + "\n")
    return directory, source, episode


def test_composed_paths_and_animation_preserve_source_and_state_coordinates(tasks, tmp_path):
    directory, source, episode = tasks
    checksum = file_hash(source)
    output = tmp_path / "visualization"
    receipt = visualize_tasks(directory, output)
    stage = Usd.Stage.Open(str(output / "trajectories.usda"))
    assert stage.GetRootLayer().subLayerPaths == [str(source)]
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z"
    assert stage.GetStartTimeCode() == 0 and stage.GetEndTimeCode() == 18
    assert stage.GetTimeCodesPerSecond() == 24
    assert not stage.GetPrimAtPath("/World/Floor_1").IsActive()
    assert not stage.GetPrimAtPath("/World/Floor_1/Structure/Room_0/Ceiling")
    ceiling = "/World/Floor_2/Structure/Room_0/Ceiling"
    assert UsdGeom.Imageable(stage.GetPrimAtPath(ceiling)).ComputeVisibility() == "invisible"
    top_slab = "/World/Floor_2/Structure/SlabEdges/Top_0"
    assert UsdGeom.Imageable(stage.GetPrimAtPath(top_slab)).ComputeVisibility() == "invisible"
    original = Usd.Stage.Open(str(source))
    assert original.GetPrimAtPath("/World/Floor_1/Structure/Room_0/Ceiling")
    assert UsdGeom.Imageable(original.GetPrimAtPath(ceiling)).ComputeVisibility() == "inherited"
    assert file_hash(source) == checksum
    body = UsdGeom.Xform(stage.GetPrimAtPath(ROOT + "/Episode_001/Agent"))
    translate, rotate = body.GetOrderedXformOps()
    assert translate.GetTimeSamples() == [0, 6, 12, 18]
    for index, state in enumerate(episode["reference_states"]):
        assert translate.Get(index * 6) == Gf.Vec3d(*state[:3])
    assert rotate.Get(0) == pytest.approx(179)
    assert rotate.Get(6) == pytest.approx(194)  # Cross +pi without a 345-degree spin.
    assert rotate.Get(3) == pytest.approx(186.5)
    route = stage.GetPrimAtPath(ROOT + "/Episode_001/Route")
    assert len(route.GetChildren()) == 1  # Turn and STOP are not drawn as zero-length cylinders.
    segment = UsdGeom.Cylinder(route.GetChildren()[0])
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(segment.GetPrim())
    height = segment.GetHeightAttr().Get()
    assert tuple(transform.Transform(Gf.Vec3d(0, 0, -height / 2))) == pytest.approx((0, 0, 3.045), abs=1e-6)
    assert tuple(transform.Transform(Gf.Vec3d(0, 0, height / 2))) == pytest.approx((-.24, -.06, 3.045), abs=1e-6)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROOT)):
        assert not prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert stage.GetPrimAtPath(receipt["camera"]).IsA(UsdGeom.Camera)
    assert receipt["episodes"][0]["episode_id"] == "one" and receipt["proxy_playback_only"]
    assert json.loads((output / "visualization.json").read_text())["episodes_sha256"] == file_hash(directory / "episodes.jsonl")


def test_selection_and_unknown_episode(tasks, tmp_path):
    directory, _, episode = tasks
    second = {**copy.deepcopy(episode), "episode_id": "two"}
    (directory / "episodes.jsonl").write_text(json.dumps(episode) + "\n" + json.dumps(second) + "\n")
    result = visualize_tasks(directory, tmp_path / "selected", episode_ids=["two"])
    assert [item["episode_id"] for item in result["episodes"]] == ["two"]
    with pytest.raises(ValueError, match="Unknown episode"):
        visualize_tasks(directory, tmp_path / "unknown", episode_ids=["three"])
    assert not (tmp_path / "unknown").exists()


@pytest.mark.parametrize("damage", ["nan", "shape", "alignment", "floor", "agent", "stop", "action"])
def test_invalid_trajectories_fail_before_creating_output(tasks, tmp_path, damage):
    directory, _, episode = tasks
    if damage == "nan":
        episode["reference_states"][0][0] = float("nan")
    elif damage == "shape":
        episode["reference_states"][0].append(4)
    elif damage == "alignment":
        episode["actions"].pop()
    elif damage == "floor":
        episode["floor_index"] = 1
    elif damage == "agent":
        episode["agent_config_sha256"] = "other"
    elif damage == "stop":
        episode["reference_states"][-1][0] += 1
    else:
        episode["actions"][0] = 8
    (directory / "episodes.jsonl").write_text(json.dumps(episode) + "\n")
    with pytest.raises(ValueError):
        visualize_tasks(directory, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_changed_source_and_existing_output_are_refused(tasks, tmp_path):
    directory, source, _ = tasks
    with pytest.raises(ValueError, match="already exists"):
        visualize_tasks(directory, tmp_path)
    source.write_text(source.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="Source USD changed"):
        visualize_tasks(directory, tmp_path / "changed")
