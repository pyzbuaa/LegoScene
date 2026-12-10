import json
import shutil
from pathlib import Path

from legoscene.pipeline.graph import run_pipeline
from legoscene.pipeline.state import PipelineState, make_config


def test_outline_json_is_in_temp_and_preview_is_outside(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PORTABLE_NO_TIMESTAMP", "1")
    monkeypatch.delenv("PORTABLE_RUN_NAME", raising=False)
    monkeypatch.delenv("PORTABLE_OUTLINE_POOL_DIR", raising=False)
    state = run_pipeline(make_config("office", output_dir=str(tmp_path), portable_outline_seed=42), until="outline")
    root = Path(state.portable["root_run_dir"])
    assert set(path.name for path in root.iterdir()) == {"temp", "floor_polygon.png", "run.log", "error.log"}
    assert Path(state.portable["layout_json"]) == root / "temp/floor_polygon.json"
    assert Path(state.portable["layout_json"]).is_file()
    assert Path(state.portable["layout_png"]).is_file()
    assert Path(state.portable["layout_png"]) == root / "floor_polygon.png"
    assert not list((root / "temp").rglob("*.png"))


def test_published_floorplans_do_not_depend_on_temp(tmp_path):
    from legoscene.pipeline.graph import _scene_node
    from legoscene.pipeline.io import publish_floorplan_outputs

    work = tmp_path / "temp"
    floor = work / "floor_1"
    floor.mkdir(parents=True)
    program = {"floor_height_m": 3, "floors": [{"index": 1}, {"index": 2, "copy": 1}, {"index": 3, "copy": 2}]}
    plan = {"boundary": {"polygon": []}, "nodes": [], "edges": []}
    (work / "building_program.json").write_text(json.dumps(program))
    (floor / "floorplan.json").write_text(json.dumps(plan))
    (floor / "round1_llm_expand.json").write_text('{"nodes": {}}')
    (floor / "seed_llm_round1_raw.txt").write_text("raw model response")
    (floor / "round1_llm_expand.png").write_bytes(b"preview")
    (work / "floor_polygon.png").write_bytes(b"outline")
    (work / "topology_graph_floor_2.png").write_bytes(b"topology")
    copied_floor = work / "floor_2"
    copied_floor.mkdir()
    (copied_floor / "floorplan.json").write_text('{"nodes": "preparation only"}')
    result = {"run_dir": str(floor), "floorplan_json": str(floor / "floorplan.json"),
              "final_json": str(floor / "round1_llm_expand.json"),
              "final_png": str(floor / "round1_llm_expand.png")}
    state = PipelineState(make_config("office"), portable={
        "output_run_dir": str(tmp_path), "root_run_dir": str(work), "run_dir": str(floor),
        "program_json": str(work / "building_program.json"),
        "layout_png": str(work / "floor_polygon.png"),
        "floorplan_jsons": {index: str(floor / "floorplan.json") for index in (1, 2, 3)},
        "per_floor_results": {"1": dict(result), "2": dict(result, copied_from=1),
                              "3": dict(result, copied_from=2)},
    })
    state.config.portable_layout_png_path = str(work / "floor_polygon.png")
    state = _scene_node(lambda current: current, publish=True)({"pipeline": state})["pipeline"]
    assert state.portable["program_json"] == str(tmp_path / "building_program.json")
    assert state.config.portable_program_json_path == state.portable["program_json"]
    for index, info in state.portable["per_floor_results"].items():
        assert info["floorplan_json"] == str(tmp_path / f"floor_{index}/floorplan.json")
        assert info["final_png"] == str(tmp_path / "floor_1/round1_llm_expand.png")
    assert state.portable["layout_png"] == str(tmp_path / "floor_polygon.png")
    assert state.config.portable_layout_png_path == state.portable["layout_png"]
    assert state.portable["floorplan_jsons"] == {
        index: str(tmp_path / f"floor_{index}/floorplan.json") for index in (1, 2, 3)}
    assert (tmp_path / "floor_1/round1_llm_expand.png").read_bytes() == b"preview"
    assert (tmp_path / "topology_graph_floor_2.png").read_bytes() == b"topology"
    assert not list(work.rglob("*.png"))
    assert {path.name for path in tmp_path.iterdir()} == {
        "temp", "building_program.json", "floor_1", "floor_2", "floor_3",
        "floor_polygon.png", "topology_graph_floor_2.png"}
    publish_floorplan_outputs(state)
    shutil.rmtree(work)
    assert json.loads(Path(state.portable["program_json"]).read_text()) == program
    for info in state.portable["per_floor_results"].values():
        assert json.loads(Path(info["floorplan_json"]).read_text()) == plan
