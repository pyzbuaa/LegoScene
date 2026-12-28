"""The sampling stage must choose both endpoints on the appropriate XYZ map."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from legoscene.navigation.spatial.support_sampling import SamplingConfig
from legoscene.navigation.spatial.map_sampling import collect_pairs, endpoint_pairs, sample_profiles


def pairs(kind, seed=100):
    # A and B are disconnected rooms on floor 7 with an indirect path via
    # floor 2. Nodes 4 and 5 form an isolated upper-floor island.
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 3], [1, 0, 3],
                       [2, 0, 3], [3, 0, 3], [0, 1, 0], [1, 1, 0]], float)
    graph = np.zeros((8, 8))
    for i, j in [(0, 2), (1, 3), (2, 3), (4, 5), (0, 6), (1, 7)]:
        graph[i, j] = graph[j, i] = 1
    return list(endpoint_pairs(kind, {7: 0., 2: 3.}, {7: np.array([0, 1, 6, 7]), 2: np.arange(2, 6)},
                               points, csr_matrix(graph), np.ones(8), np.random.RandomState(seed),
                               limit=50, max_path_m=8.))


@pytest.mark.parametrize("kind", ["upstairs", "downstairs", "flat"])
def test_samples_come_from_the_correct_connected_floor_pairs(kind):
    rows = pairs(kind)
    assert rows and rows == pairs(kind)
    assert len({(r["start"], r["goal"]) for r in rows}) == len(rows)
    assert all(r["start"] != r["goal"] for r in rows)
    if kind == "flat":
        assert {frozenset((r["start"], r["goal"])) for r in rows} == {
            frozenset(t) for t in ((0, 6), (1, 7), (2, 3), (4, 5))}
    else:
        order = (7, 2) if kind == "upstairs" else (2, 7)
        assert all((r["start_floor"], r["goal_floor"]) == order for r in rows)
        assert not {4, 5}.intersection(v for r in rows for v in (r["start"], r["goal"]))


def test_failed_candidate_does_not_change_quota_or_starve_other_tasks():
    def make(kind, pair):
        if pair == 0:
            raise ValueError("collider")
        return (kind, pair)
    episodes = []
    requested, outcomes, rejections = collect_pairs(
        SamplingConfig(max_episodes=4), episodes, lambda k, limit: [0, 1, 2], make)
    assert episodes == [("flat", 1), ("upstairs", 1), ("downstairs", 1), ("flat", 2)]
    assert requested == 4 and rejections == {"collider": 3}
    assert [r["attempts"] for r in outcomes] == [3, 2, 2]


def test_no_route_is_explicit_and_never_filled_by_fixed_points():
    cfg = SamplingConfig(max_episodes=2, task_types=["under_table"])
    out = []
    _, outcomes, _ = collect_pairs(cfg, out, lambda *args: iter(()), pytest.fail)
    assert not out and outcomes[0]["attempts"] == 0 and outcomes[0]["episodes"] == 0


def test_low_and_standing_goals_use_separate_controller_maps():
    with pytest.raises(ValueError, match="separately"):
        SamplingConfig(task_types=["flat", "under_table"])
    with pytest.raises(ValueError, match="coordinates"):
        SamplingConfig(endpoint_mode="support", target_ids=["bookcase"])


def test_suite_refuses_a_different_building(monkeypatch, tmp_path):
    from legoscene.navigation.spatial import pipeline, surface_pipeline
    def fake(path):
        return path, dict(planner=surface_pipeline.PLANNER, scene_usd=str(path), levels=[])
    monkeypatch.setattr(pipeline, "load_map", fake)
    with pytest.raises(ValueError, match="same building"):
        sample_profiles(tmp_path/"a", tmp_path/"b", tmp_path/"out")
    assert not (tmp_path/"out").exists()
