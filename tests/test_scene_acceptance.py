import json

import pytest

from scripts.accept_scenes import inspect_scene


@pytest.fixture
def result_dir(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usda"))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Floor_1")
    stage.GetRootLayer().Save()
    (tmp_path / "scene.validation.json").write_text(json.dumps({"passed": True, "instance_count": 1}))
    (tmp_path / "layout_validation.json").write_text(json.dumps([{"passed": True}]))
    (tmp_path / "floor_1").mkdir()
    (tmp_path / "floor_1/scene.json").write_text(json.dumps({
        "openings_validation": {"passed": True}, "floor_objects": [], "wall_objects": [],
        "layout_results": {"office": {"solver_status": "PARTIAL"}}}))
    return tmp_path


def test_acceptance_records_layout_limits_without_hiding_them(result_dir):
    report = inspect_scene(result_dir, 1)
    assert report["passed"] and report["layout_failures"] == []
    assert report["partial_rooms"]
    assert report["physics_simulation_verified"] is False


def test_acceptance_rejects_empty_scene_or_missing_floor(result_dir):
    assert not inspect_scene(result_dir, 2)["passed"]
    path = result_dir / "scene.validation.json"
    path.write_text(json.dumps({"passed": True, "instance_count": 0}))
    assert "no_asset_instances" in inspect_scene(result_dir, 1)["errors"]


def test_acceptance_rejects_failed_export_validation(result_dir):
    (result_dir / "scene.validation.json").write_text(json.dumps({"passed": False, "instance_count": 1}))
    assert not inspect_scene(result_dir, 1)["passed"]


@pytest.mark.parametrize("damage", ["missing_room", "failed_layout"])
def test_acceptance_rejects_missing_rooms_and_failed_room_requirements(result_dir, damage):
    if damage == "missing_room":
        path = result_dir / "floor_1/scene.json"
        scene = json.loads(path.read_text())
        scene["unrealized_rooms"] = [{"id": "kitchen", "type": "Entities"}]
        path.write_text(json.dumps(scene))
    else:
        (result_dir / "layout_validation.json").write_text(json.dumps([{"passed": False}]))
    report = inspect_scene(result_dir, 1)
    assert not report["passed"]
    assert report["errors"]
