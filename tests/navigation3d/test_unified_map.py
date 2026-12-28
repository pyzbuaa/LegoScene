import sys
from types import SimpleNamespace

import numpy as np
import pytest

from legoscene.navigation.spatial import surface_pipeline as pipeline
from legoscene.navigation.spatial.cli import DEFAULT_MAP
from legoscene.navigation.spatial.io import file_hash, read, read_lines, write
from legoscene.navigation.spatial.surface_graph import BodyEnvelope, Obstacles, Supports, make_graph
from legoscene.navigation.spatial.passage_sampling import PASSAGE_ENVELOPE, passage_candidates


def plane(path, x, y, z):
    v = np.array([[-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]])
    return dict(path=path, low=v.min(0), high=v.max(0), triangles=v[[[0, 1, 2], [2, 3, 0]]], closed=False)


def test_static_passage_envelope_is_independent_of_shared_headroom():
    assert read(DEFAULT_MAP)["planning"]["minimum_headroom_m"] == .33
    assert PASSAGE_ENVELOPE.inflated_half_extent[2] + PASSAGE_ENVELOPE.root_band_m[1] == pytest.approx(.385)


@pytest.mark.parametrize("config,reason", [
    ({"planning": {"passage_execution_config": "unused.json"}}, "static planning only"),
    ({"locomotion": {"wtw_profile": "unused.json"}}, "standing Go2 policy"),
    ({"planning": {"passage_envelope": {"clearance_m": -1}}}, "Body envelope"),
])
def test_invalid_passage_configuration_fails_before_loading_the_scene(tmp_path, config, reason):
    with pytest.raises(ValueError, match=reason):
        pipeline.build_surface(tmp_path / "config.json", tmp_path / "out", config)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("clearance,available", [(.32, False), (.3299, False), (.3300, True), (.35, True)])
def test_planner_selects_opposite_sides_at_minimum_clearance(clearance, available):
    points = np.array([[0., y, 0.] for y in np.arange(-2., 2.01, .1)])
    objects = [plane("/World/Objects/table", 1., .30, clearance)]
    planning = Obstacles(objects, minimum_headroom_m=read(DEFAULT_MAP)["planning"]["minimum_headroom_m"])
    pairs = list(passage_candidates(points, {1: np.arange(len(points))}, objects, BodyEnvelope(),
                                    np.random.RandomState(8), min_path_m=0., max_path_m=5.,
                                    planning_obstacles=planning))
    assert bool(pairs) == available


def test_geometric_path_survives_static_envelope_rejection(tmp_path, monkeypatch):
    # A roof can satisfy the shared map but fail the separate envelope check.
    cfg = read(DEFAULT_MAP)
    objects = [plane("/Walk/Floor", .6, 1.8, 0.), plane("/World/Objects/table", .6, .25, .32)]
    pts, edges = make_graph(Supports(objects, ["/Walk/*"], .32),
                            Obstacles(objects, minimum_headroom_m=.32), .14, .06, .32)
    np.savez(tmp_path/"support_graph.npz", points=pts, edges=edges)
    metadata = dict(scene_id="synthetic", scene_usd="fixture.usda", levels=[cfg["levels"][0]],
                    minimum_headroom_m=.32, locomotion=cfg["locomotion"], max_step_m=.06, max_grade=.32,
                    spacing_m=.14, walkable_prim_patterns=["/Walk/*"], input_sha256={},
                    output_sha256={"support_graph.npz": file_hash(tmp_path/"support_graph.npz")})
    write(tmp_path/"metadata.json", metadata)
    write(tmp_path/"task.json", dict(task_types=["under_table"], max_episodes=1))
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(Usd=SimpleNamespace(
        Stage=SimpleNamespace(Open=lambda _: True))))
    monkeypatch.setattr(pipeline, "collision_geometry", lambda _: (objects, []))
    monkeypatch.setattr(pipeline, "scene_layers", lambda _: [])
    out = tmp_path/"out"
    with pytest.raises(ValueError, match="No supported routes were certified"):
        pipeline.sample_surface(tmp_path, metadata, out, tmp_path/"task.json")
    plans = read_lines(out/"planning_paths.jsonl")
    assert plans and not any(p["execution_certified"] for p in plans)
    assert not read_lines(out/"episodes.jsonl")
    assert min(abs(np.asarray(plans[0]["reference_path_xyz_m"])[:, 1])) < .01
    info = read(out/"sampling_report.json")
    assert info["minimum_headroom_m"] == .32
    assert info["planning_paths_sha256"] == file_hash(out/"planning_paths.jsonl")
    assert any("too tall" in why for why in info["rejected_candidates"])


@pytest.mark.parametrize("fixed", [False, True])
def test_passage_has_geometry_but_no_executable_route(tmp_path, monkeypatch, fixed):
    from legoscene.navigation.spatial.pipeline import load_tasks

    table = "/World/Objects/table"
    objects = [plane("/Walk/Floor", 1., 2., 0.), plane(table, .7, .25, .42)]
    points, edges = make_graph(Supports(objects, ["/Walk/*"], .32),
                               Obstacles(objects, minimum_headroom_m=.33), .14, .06, .32)
    np.savez(tmp_path/"support_graph.npz", points=points, edges=edges)
    meta = dict(scene_id="synthetic", scene_usd=str(tmp_path / "fixture.usda"), levels=[read(DEFAULT_MAP)["levels"][0]],
                minimum_headroom_m=.33, max_step_m=.06, max_grade=.32,
                spacing_m=.14, walkable_prim_patterns=["/Walk/*"], input_sha256={},
                output_sha256={"support_graph.npz": file_hash(tmp_path/"support_graph.npz")})
    write(tmp_path/"metadata.json", meta)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(Usd=SimpleNamespace(
        Stage=SimpleNamespace(Open=lambda _: True))))
    monkeypatch.setattr(pipeline, "collision_geometry", lambda _: (objects, []))
    monkeypatch.setattr(pipeline, "scene_layers", lambda path: [[str(path.resolve()), "a"*64]])
    monkeypatch.setattr(pipeline, "validate_route", lambda *args: pytest.fail("Static plan sent to controller"))
    if fixed:
        crossing = dict(start_position_m=[0., -1.4, 0.], goal_position_m=[0., 1.4, 0.],
                        passage_prim_path=table, instruction="Cross beneath the table.")
        settings = dict(task_types=["under_table"], fixed_tasks=[crossing])
    else:
        settings = dict(task_types=["under_table"], max_episodes=1)
    write(tmp_path/"task.json", settings)
    out = tmp_path/"out"
    pipeline.sample_surface(tmp_path, meta, out, tmp_path/"task.json")
    _, report, episodes = load_tasks(out)
    task, = episodes
    assert report["planning_only"] and not report["locomotion"]
    assert task["task"] == "under_table" and task["planning_only"] and task["route"]["planning_only"]
    assert not task["robot_traversal_verified"] and "forward_speed_m_s" not in task
    assert "max_seconds" not in task and task["environment_corridor"]["cells"]
    source = task["navigation_source"]
    assert source["overhead_passage"] == task["route"]["overhead_passage"]
    assert source["overhead_passage"]["prim_path"] == table
    assert source["overhead_passage"]["proxy_clearance_above_m"] == pytest.approx(.035)
    assert source["algorithm"] == "A*" and "execution_reference_path_xyz_m" not in source
    if not fixed:
        plan, = read_lines(out/"planning_paths.jsonl")
        assert plan["planning_only"] and not plan["execution_certified"]


def test_standing_detour_never_replaces_the_shortest_map_label(tmp_path, monkeypatch):
    cfg = read(DEFAULT_MAP)
    objects = [plane("/Walk/Floor", 3., 2., 0.), plane("/World/Beam", .25, .4, .32)]
    points, edges = make_graph(Supports(objects, ["/Walk/*"], .32),
                               Obstacles(objects, minimum_headroom_m=.32), .2, .06, .32)
    np.savez(tmp_path/"support_graph.npz", points=points, edges=edges)
    metadata = dict(scene_id="synthetic", scene_usd="fixture.usda", levels=[cfg["levels"][0]],
                    minimum_headroom_m=.32, locomotion=cfg["locomotion"], max_step_m=.06, max_grade=.32,
                    spacing_m=.2, walkable_prim_patterns=["/Walk/*"], input_sha256={},
                    output_sha256={"support_graph.npz": file_hash(tmp_path/"support_graph.npz")})
    write(tmp_path/"metadata.json", metadata)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(Usd=SimpleNamespace(
        Stage=SimpleNamespace(Open=lambda _: True))))
    monkeypatch.setattr(pipeline, "collision_geometry", lambda _: (objects, []))
    monkeypatch.setattr(pipeline, "scene_layers", lambda _: [["fixture", "a"*64]])
    fixed = dict(start_position_m=[-2., 0., 0.], goal_position_m=[2., 0., 0.], instruction="Walk")
    pipeline.sample_surface(tmp_path, metadata, tmp_path/"out", None, fixed_task=fixed)
    source = read_lines(tmp_path/"out/episodes.jsonl")[0]["navigation_source"]
    assert source["execution_rerouted"]
    assert source["reference_length_m"] == pytest.approx(4.)
    assert source["execution_reference_length_m"] > source["reference_length_m"]
    assert np.max(np.abs(np.array(source["execution_reference_path_xyz_m"])[:, 1])) > .8
    assert np.allclose(np.array(source["execution_reference_path_xyz_m"])[[0, -1]],
                       np.array(source["reference_path_xyz_m"])[[0, -1]])


def test_travel_clearance_prefers_room_without_replacing_metric_reference(tmp_path, monkeypatch):
    cfg = read(DEFAULT_MAP)
    objects = [plane("/Walk/Floor", 3., 1.2, 0.)]
    points, edges = make_graph(Supports(objects, ["/Walk/*"], .32),
                               Obstacles(objects, minimum_headroom_m=.33), .2, .06, .32)
    np.savez(tmp_path/"support_graph.npz", points=points, edges=edges)
    metadata = dict(scene_id="synthetic", scene_usd="fixture.usda", levels=[cfg["levels"][0]],
                    minimum_headroom_m=.33, locomotion=cfg["locomotion"], max_step_m=.06,
                    max_grade=.32, spacing_m=.2, walkable_prim_patterns=["/Walk/*"], input_sha256={},
                    output_sha256={"support_graph.npz":file_hash(tmp_path/"support_graph.npz")})
    write(tmp_path/"metadata.json", metadata)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(Usd=SimpleNamespace(
        Stage=SimpleNamespace(Open=lambda _: True))))
    monkeypatch.setattr(pipeline, "collision_geometry", lambda _: (objects, []))
    monkeypatch.setattr(pipeline, "scene_layers", lambda _: [["fixture", "a"*64]])
    fixed = dict(start_position_m=[-2., -1., 0.], goal_position_m=[2., -1., 0.], instruction="Walk")
    pipeline.sample_surface(tmp_path, metadata, tmp_path/"out", None, fixed_task=fixed)
    task = read_lines(tmp_path/"out/episodes.jsonl")[0]
    source = task["navigation_source"]
    assert source["reference_length_m"] == pytest.approx(4.)
    assert source["execution_rerouted"]
    assert np.max(np.asarray(source["execution_reference_path_xyz_m"])[:,1]) > -.8
    assert "corridor" not in task and task["route"]["environment_margin_m"] == .05
