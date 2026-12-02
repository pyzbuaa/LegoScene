import ast
import copy
import importlib.util
import json
import os
import re
from datetime import datetime
from pathlib import Path

import matplotlib
import pytest
from shapely.geometry import Polygon

matplotlib.use("Agg")

from legoscene.layout import outline
from legoscene.pipeline import nodes as pipeline
from legoscene.pipeline.graph import run_pipeline
from legoscene.pipeline.state import PipelineConfig, PipelineState, make_config


@pytest.fixture(autouse=True)
def isolated_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "PORTABLE_RUN_NAME", "PORTABLE_NO_TIMESTAMP",
        "PORTABLE_OUTLINE_POOL_DIR", "PORTABLE_OUTLINE_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PORTABLE_NO_TIMESTAMP", "1")


@pytest.fixture
def reference():
    root = Path(os.getenv(
        "MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")
    ))
    source = root / "generation/outline_generator.py"
    if not source.is_file():
        pytest.skip("MANSION reference checkout is not available")
    spec = importlib.util.spec_from_file_location("mansion_reference_outline", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return root, module


@pytest.mark.parametrize("area,seed", [(36, 0), (90, 1), (200, 42), (500, 7)])
def test_outline_geometry_and_reproducibility(area, seed):
    coords = outline.generate_outline(area, seed)
    polygon = Polygon(coords)
    assert coords == outline.generate_outline(area, seed)
    assert polygon.is_valid and polygon.area > 0
    assert not polygon.interiors
    assert coords[0] != coords[-1]
    assert min(x for x, _ in coords) == min(y for _, y in coords) == 0
    assert all(x == int(x) and y == int(y) for x, y in coords)
    assert all(
        (x1 == x2) != (y1 == y2)
        for (x1, y1), (x2, y2) in zip(coords, coords[1:] + coords[:1])
    )


@pytest.mark.parametrize("area", [4, 36, 90, 200, 500, 1234.5])
@pytest.mark.parametrize("seed", [0, 1, 42])
def test_algorithm_matches_mansion(reference, area, seed):
    _, original = reference
    assert outline.generate_outline(area, seed) == original.generate_outline(area, seed)
    assert outline.generate_outline(area, seed, True) == original.generate_outline(area, seed, True)


def test_graph_outputs(tmp_path):
    cfg = make_config("两层办公楼", floors=2, area=200, portable_outline_seed=42)
    state = run_pipeline(cfg, until="outline")
    run_dir = tmp_path / "llm_planning_output/两层办公楼/temp"
    data = json.loads((run_dir / "floor_polygon.json").read_text())
    actual = Polygon(data["nodes"]["main"]["polygon"]).area
    assert data == {
        "nodes": {"main": {"polygon": data["nodes"]["main"]["polygon"], "area": actual}},
        "total_area": actual,
        "meta": {
            "effective_area_for_geometry": 200.0,
            "raw_target_area": 200.0,
            "scale_factor": 1.0,
            "real_world_total_area": actual,
        },
    }
    assert Path(state.portable["layout_png"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert state.portable["requirement"] == "两层办公楼"
    assert state.portable["floors"] == 2
    assert state.portable["area"] == 200
    assert state.portable["boundary_json"] == state.portable["layout_json"]
    assert state.config.portable_layout_json_path == state.portable["layout_json"]
    assert state.config.portable_layout_png_path == state.portable["layout_png"]
    assert state.portable["preferred_grid_size"] in (1.0, 2.0)


def test_run_directory_priority_and_timestamp(tmp_path, monkeypatch):
    monkeypatch.setenv("PORTABLE_RUN_NAME", "环境 名称")
    cfg = make_config("需求名称", output_dir=str(tmp_path))
    state = PipelineState(cfg, {"run_name_override": "指定/名称"})
    pipeline.portable_setup_run_from_data(state)
    assert Path(state.portable["output_run_dir"]).name == "指定_名称"
    state = pipeline.portable_setup_run_from_data(PipelineState(copy.deepcopy(cfg)))
    assert Path(state.portable["output_run_dir"]).name == "环境_名称"
    monkeypatch.delenv("PORTABLE_NO_TIMESTAMP")
    state = pipeline.portable_setup_run_from_data(PipelineState(copy.deepcopy(cfg)))
    assert re.fullmatch(r"环境_名称_\d{8}_\d{6}", Path(state.portable["output_run_dir"]).name)


def test_original_area_and_floor_defaults():
    cfg = PipelineConfig(portable_floors=0)
    state = pipeline.portable_setup_run_from_data(PipelineState(cfg))
    assert state.portable["floors"] == 1
    assert state.portable["area"] == state.portable["area_raw"] == 90


def original_nodes(root, original):
    """Load only the original stage functions, without model/asset dependencies."""
    functions = []
    for path, names in (
        ("pipeline/nodes/portable_setup_run_from_data.py",
         {"_sanitize_name", "portable_setup_run_from_data"}),
        ("pipeline/nodes/portable_setup.py", {"portable_generate_outline"}),
    ):
        tree = ast.parse((root / path).read_text())
        functions.extend(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names)
    for function in functions:
        for node in ast.walk(function):
            if isinstance(node, ast.ImportFrom) and node.module == "mansion.generation.outline_generator":
                node.module = "legoscene.layout.outline"
    tree = ast.Module(body=ast.parse("from __future__ import annotations").body + functions, type_ignores=[])
    namespace = dict(
        os=os, re=re, json=json, Path=Path, datetime=datetime,
        generate_outline=original.generate_outline,
        is_even_grid_aligned=original.is_even_grid_aligned,
        _shoelace_area=original._shoelace_area, _save_png=original._save_png,
    )
    exec(compile(tree, "mansion_reference_nodes", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("source", [
    "random", "external", "pool", "default_pool", "pool_key", "empty_pool", "broken_pool",
])
def test_stage_outputs_match_mansion(reference, tmp_path, monkeypatch, source):
    root, original = reference
    nodes = original_nodes(root, original)
    external = tmp_path / "external.json"
    external.write_text(json.dumps({"polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}))
    cfg = make_config(
        "reference office", floors=3, area=200, portable_outline_seed=42,
        output_dir=str(tmp_path / "new"),
        portable_outline_json_path=str(external) if source != "random" else None,
    )
    if source not in ("random", "external"):
        pool = tmp_path / ("boundary_pool" if source == "default_pool" else "pool")
        pool.mkdir()
        if source != "default_pool":
            monkeypatch.setenv("PORTABLE_OUTLINE_POOL_DIR", str(pool))
        if source == "broken_pool":
            (pool / "a.json").write_text("not JSON")
        elif source != "empty_pool":
            (pool / "a.json").write_text(json.dumps({"nodes": {"main": {
                "polygon": [[0, 0], [12, 0], [12, 8], [4, 8], [4, 12], [0, 12]]
            }}}))
            (pool / "b.json").write_text(external.read_text())
        if source == "pool_key":
            monkeypatch.setenv("PORTABLE_OUTLINE_KEY", "another-key")
    expected = PipelineState(copy.deepcopy(cfg))
    expected.config.portable_output_dir = str(tmp_path / "original")
    nodes["portable_setup_run_from_data"](expected)
    nodes["portable_generate_outline"](expected)
    actual = run_pipeline(cfg, until="outline")
    assert json.loads(Path(actual.portable["layout_json"]).read_text()) == json.loads(
        Path(expected.portable["layout_json"]).read_text()
    )
    for key in ("requirement", "floors", "area", "area_raw", "preferred_grid_size"):
        assert actual.portable[key] == expected.portable[key]
    if source in ("empty_pool", "broken_pool"):
        assert json.loads(Path(actual.portable["layout_json"]).read_text())["nodes"]["main"]["polygon"] == [
            list(point) for point in outline.generate_outline(200, 42)
        ]


def test_generator_failure_uses_original_fallback(monkeypatch):
    def fail(*args):
        raise RuntimeError("generation failed")
    monkeypatch.setattr(outline, "_random_outline_from_rect", fail)
    assert outline.generate_outline(200, 42) == outline.generate_outline(200, 42, True)
