import json
import sys

import pytest

from legoscene.assets.config import load_scene_config
from legoscene.pipeline import graph, nodes
from legoscene.pipeline.state import PipelineState, make_config
from legoscene.scene import pipeline
from scripts import run


def test_empty_building_skips_asset_loading(tmp_path):
    config_path = tmp_path / "scene.json"
    config_path.write_text(json.dumps({"assets": {"metadata": "missing.json"}}))
    config = make_config("empty office", output_dir=str(tmp_path / "runs"),
                         scene_config_path=str(config_path), empty_building=True)
    state = nodes.portable_setup_run_from_data(PipelineState(config))
    assert state.resources.assets is None
    assert state.resources.scene_config == load_scene_config(config_path)


def test_empty_building_graph_omits_furniture_stages(monkeypatch):
    from langgraph.graph import StateGraph
    called = []

    def action(name):
        def apply(state):
            called.append(name)
            return state
        return apply

    def floorplan_graph(config):
        result = StateGraph(graph.GraphState)
        name = f"after_floor_{config.portable_floors}"
        result.add_node(name, graph._scene_node(action("floorplan")))
        result.set_entry_point(name)
        result.set_finish_point(name)
        return result
    monkeypatch.setattr(graph, "_build_floorplan_graph", floorplan_graph)
    monkeypatch.setattr(pipeline, "SCENE_STAGES", [
        (name, action(name)) for name in ("structure", "objects", "layout", "usd")
    ])
    graph.run_pipeline(make_config("office", empty_building=True), until="usd")
    assert called == ["floorplan", "structure", "usd"]


@pytest.mark.parametrize("until", ["objects", "layout"])
def test_empty_building_rejects_furniture_stops(until):
    with pytest.raises(ValueError, match="empty"):
        graph.run_pipeline(make_config("office", empty_building=True), until=until)


@pytest.mark.parametrize("resume", [False, True])
def test_empty_building_cli_passes_mode(tmp_path, monkeypatch, resume):
    config_path = tmp_path / "scene.json"
    config_path.write_text("{}")
    arguments = ["run.py", "--scene-config", str(config_path), "--empty-building"]
    if resume:
        arguments += ["--resume", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", arguments)
    called = []

    def generate(config, *args, **kwargs):
        called.append(config)
        assert kwargs["until"] == "usd"
        return PipelineState(config)

    monkeypatch.setattr(run, "run_pipeline", generate)
    monkeypatch.setattr(pipeline, "resume_scene", generate)
    run.main()
    assert len(called) == 1 and called[0].empty_building


@pytest.mark.parametrize("until", [None, "objects", "layout"])
def test_empty_building_cli_rejects_missing_config_or_furniture_stop(tmp_path, monkeypatch, until):
    arguments = ["run.py", "--empty-building"]
    if until is not None:
        config_path = tmp_path / "scene.json"
        config_path.write_text("{}")
        arguments += ["--scene-config", str(config_path), "--until", until]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("floors", [1, 2])
@pytest.mark.parametrize("source", ["assets", "procedural"])
def test_empty_building_exports_actual_usd_without_assets(tmp_path, monkeypatch, floors, source):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    rooms = [{"id": "main", "type": "main", "polygon": [[0, 0], [8, 0], [8, 8], [0, 8]]}]
    if floors == 2:
        rooms = [
            {"id": "stair_1", "type": "stair", "polygon": [[0, 0], [3, 0], [3, 5], [0, 5]]},
            {"id": "main", "type": "main",
             "polygon": [[3, 0], [8, 0], [8, 8], [0, 8], [0, 5], [3, 5]]},
        ]
    floorplan = {"boundary": {"polygon": [[0, 0], [8, 0], [8, 8], [0, 8]]}, "nodes": rooms, "edges": []}
    plan_path = tmp_path / "floorplan.json"
    plan_path.write_text(json.dumps(floorplan))
    program = tmp_path / "building_program.json"
    program.write_text(json.dumps({"floor_height_m": 3.2}))
    manifest = {
        "run_dir": str(tmp_path), "requirement": "office", "program_json": str(program),
        "floorplan_jsons": {index: str(plan_path) for index in range(1, floors + 1)},
    }
    (tmp_path / "floorplans_manifest.json").write_text(json.dumps(manifest))
    config_path = tmp_path / "scene.json"
    source_config = {"assets": {"metadata": "missing.json"}} if source == "assets" else {
        "procedural": {"objects": [{"id": "ignored", "type": "table",
                                    "placement": {"room_id": "missing", "position_xy_m": [0, 0]}}]}}
    config_path.write_text(json.dumps(source_config))
    config = make_config("office", scene_config_path=str(config_path), empty_building=True)

    class LLM:
        calls = 0

        def chat(self, messages):
            self.calls += 1
            prompt = messages[0]["content"]
            assert isinstance(prompt, str), "No furniture or approximate-material request is expected"
            if "designing the connections" in prompt:
                return "main | stair_1 | doorframe | double | N/A" if floors == 2 else ""
            assert "designing the windows" in prompt
            return "main | north | fixed | (150, 120) | 1 | 90"

    llm = LLM()
    monkeypatch.setattr(pipeline, "OpenAIWrapper", lambda path: llm)
    state = pipeline.resume_scene(config, tmp_path, until="structure")
    assert state.resources.assets is None and llm.calls == floors * 2
    assert all(item["status"] == "ok" for item in state.portable["structure_results"].values())
    pipeline.prepare_stairs(state)
    pipeline.export_scene_node(state)
    stage = Usd.Stage.Open(state.portable["scene_usd"])
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
    for index in range(1, floors + 1):
        prefix = f"/World/Floor_{index}"
        assert stage.GetPrimAtPath(prefix + "/Structure")
        assert stage.GetPrimAtPath(prefix + "/Lighting/Ceiling")
        assert not stage.GetPrimAtPath(prefix + "/Objects")
        assert not stage.GetPrimAtPath(prefix + "/Procedural")
        scene = json.loads((tmp_path / f"floor_{index}/scene.json").read_text())
        assert not (scene["floor_objects"] or scene["wall_objects"] or scene["small_objects"])
    assert not stage.GetPrimAtPath("/World/Materials/Wall")
    assert not stage.GetPrimAtPath("/World/Materials/Floor")
    assert not (tmp_path / "structural_materials.json").exists()
    report = json.loads((tmp_path / "scene.validation.json").read_text())
    assert report["passed"] and report["instance_count"] == 0
    assert all(item["passed"] for item in json.loads((tmp_path / "layout_validation.json").read_text()))
