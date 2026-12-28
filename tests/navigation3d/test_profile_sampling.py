import numpy as np
import pytest
from scipy.sparse import diags

from legoscene.navigation.spatial.profile_sampling import ProfileEndpoints, stair_context


def chain(heights, levels, step=.2):
    n = len(heights)
    xyz = np.c_[np.arange(n) * step, np.zeros(n), heights]
    # Nonmetric graph weights must not leak into the distance bounds.
    graph = diags([7., 7.], [-1, 1], shape=(n, n), format="csr")
    floors = {key: np.flatnonzero(xyz[:, 2] == z) for key, z in levels.items()}
    return ProfileEndpoints(levels, floors, xyz, graph, np.ones(n), np.random.RandomState(183))


def test_stair_endpoints_bound_both_landings_and_keep_continuous_flights():
    batch = chain([0.]*80 + [.05, .10] + [.15]*6 + [.20, .25] + [.30]*60, {9: 0., 2: .30})
    for kind in ("upstairs", "downstairs"):
        pairs = list(batch.stairs(kind, 6))
        assert len(pairs) == 6
        assert len({(p["start"], p["goal"]) for p in pairs}) == 6
        for p in pairs:
            a, b = p["start"], p["goal"]
            assert (a < b) == (kind == "upstairs")
            route = batch.points[min(a,b):max(a,b)+1]
            margins = stair_context(route if a < b else route[::-1])
            assert all(.45 <= distance <= 1.61 for distance in margins.values())
            assert np.count_nonzero(route[:, 2] == .15) == 6
    with pytest.raises(ValueError, match="short supported"):
        stair_context(batch.points)


def test_journey_can_cross_multiple_levels_in_both_directions():
    batch = chain([0.]*5 + [.05, .10] + [.15]*24 + [.20, .25] + [.30]*5,
                  {9: 0., 2: .15, 5: .30})
    for kind, direction in (("upstairs", (9, 5)), ("downstairs", (5, 9))):
        pairs = list(batch.connected(kind, 30, 6.7, 8.))
        assert pairs
        assert all((p["start_floor"], p["goal_floor"]) == direction for p in pairs)
    # A single action covers one staircase, not two connected by a long hall.
    assert {(a, b) for a, b, _, _ in batch.staircases} == {(9, 2), (2, 5)}


def test_single_level_short_flat_uses_floor_metric_only():
    batch = chain([0.]*150, {5: 0.})
    assert not list(batch.stairs("upstairs", 10))
    assert not list(batch.connected("downstairs", 10, 1., 4.))
    flat = list(batch.connected("flat", 10, .95, 1.45))
    assert len(flat) == 10
    for pair in flat:
        assert 5 <= abs(pair["start"]-pair["goal"]) <= 7


def test_only_journey_can_omit_fixed_instruction():
    from legoscene.navigation.spatial.support_sampling import SamplingConfig

    endpoints = dict(start_position_m=[0, 0, 0], goal_position_m=[1, 2, 3])
    task = SamplingConfig(collection_profile="journey", fixed_tasks=[endpoints])
    assert task.fixed_tasks[0].instruction is None
    for profile in (None, "action"):
        with pytest.raises(ValueError, match="instruction"):
            SamplingConfig(collection_profile=profile, fixed_tasks=[endpoints])
    with pytest.raises(ValueError):
        SamplingConfig(collection_profile="journey", fixed_tasks=[dict(endpoints, instruction=" ")])
