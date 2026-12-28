"""Regression checks for a turn with a normal parallel to the stair flight."""

from copy import deepcopy

import numpy as np
import pytest

from legoscene.navigation.spatial.environment import _cell, locate_environment
from legoscene.navigation.spatial.io import seal
from legoscene.navigation.spatial.navigation_corridor import build_navigation_corridor
from legoscene.navigation.spatial.stair_sections import expand_stair_sections
from legoscene.navigation.spatial.training_sections import refresh_sections


def _tread(i, y, z, x=(-0.5, 0.5)):
    corners = np.array([[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]])
    return _cell(i, corners, np.array([0.0, 0.0, z]), 3.0, False)


def _turn(*, descending=False, gap=0.0, stop_early=False, max_step=None):
    # The measured trajectory enters along Y, turns through 90 degrees,
    # traverses the central tread and then turns along Y once more.
    cells = [
        _tread(0, (-0.42, -0.14), 0.0),
        _tread(1, (-0.14, 0.14), 0.05),
        _tread(2, (0.14 + gap, 0.42), 0.1),
        _tread(3, (0.42, 0.70), 0.15),
    ]
    env = seal(dict(cells=cells, **({} if max_step is None else {"max_step_m": max_step})))
    xyz = np.vstack(
        (
            np.linspace([-0.15, -0.4, 0.3], [-0.15, 0, 0.35], 21),
            np.linspace([-0.15, 0, 0.35], [0.15, 0, 0.35], 21)[1:],
            np.linspace([0.15, 0, 0.35], [0.15, 0.6, 0.45], 31)[1:],
        )
    )
    if stop_early:
        xyz = xyz[:45]
    if descending:
        xyz = xyz[::-1]
    samples = [
        {
            "state_index": i,
            "time_s": 0.02 * i,
            "root_xyz_m": xyz[i].tolist(),
            "covered": bool(ids),
            "containing_cell_ids": ids,
        }
        for i, ids in enumerate(locate_environment(env, xyz))
    ]
    nav, rows = build_navigation_corridor(env, samples, task="downstairs" if descending else "upstairs")
    return nav, rows, env


@pytest.mark.parametrize("descending", [True, False])
def test_turn_uses_observed_neighbors_without_bridging_the_next_tread(descending):
    nav, rows, env = _turn(descending=descending)
    baseline = deepcopy((nav, rows, env))
    expanded = expand_stair_sections(nav, rows, env)
    assert (nav, rows, env) == baseline
    assert expanded["identity"] == nav["identity"]
    assert expanded["environment_identity"] == env["identity"]
    labels = refresh_sections(expanded, rows)
    mid = min(labels, key=lambda r: np.linalg.norm(r["root_xyz_m"][:2]))
    i = mid["segment_index"]
    before, after = nav["segments"][i], expanded["segments"][i]
    assert mid["source_left_clearance_m"] == pytest.approx(0.14)
    assert mid["left_clearance_m"] == mid["right_clearance_m"] == pytest.approx(0.42)
    assert before["half_length_m"] == after["half_length_m"]
    assert after["half_width_m"] == pytest.approx(0.42)
    assert len(after["cell_ids"]) == 3
    assert set(before["cell_ids"]) <= set(after["cell_ids"])
    assert len({c["id"] for c in expanded["cells"]}) == len(expanded["cells"])
    parents = {c["id"]: c for c in env["cells"]}
    for c in expanded["cells"]:
        parent = parents[c["environment_cell_id"]]
        vertices = np.asarray(c["vertices"])
        assert (vertices @ np.array(parent["A"]).T <= np.array(parent["b"]) + 1.0e-6).all()
        assert c["ceiling_plane"][2] == pytest.approx(c["support_plane"][2] + c["height_m"])
        if c["segment_index"] == i:
            assert np.max(abs(vertices[:, 0])) <= before["half_length_m"] + 1.0e-6


@pytest.mark.parametrize("options", [{"gap": 0.002}, {"stop_early": True}])
def test_gap_or_unvisited_neighbor_does_not_extend_the_opening(options):
    nav, rows, env = _turn(**options)
    expanded = expand_stair_sections(nav, rows, env)
    mid = refresh_sections(expanded, rows)[30]
    assert mid["left_clearance_m"] == pytest.approx(0.14)
    assert mid["right_clearance_m"] == pytest.approx(0.42)


def test_step_limit_and_environment_identity():
    nav, rows, env = _turn(max_step=0.04)
    assert expand_stair_sections(nav, rows, env) == nav
    with pytest.raises(ValueError, match="binding"):
        expand_stair_sections(nav, rows, dict(env, identity="different"))
