"""CPU-only display tests using synthetic world-coordinate training cells."""
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("cv2")

from legoscene.navigation.spatial.corridor_overlay import CorridorOverlay, _shell


def box(y0, y1, z=0., x0=-.3, x1=.3):
    base = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return np.concatenate([base, base + [0., 0., .5]])


def recording(*boxes):
    cells = [{"id": str(i), "vertices": b.tolist()} for i, b in enumerate(boxes)]
    nav = {"segments": [{"cell_ids": [c["id"] for c in cells], "progress_range_m": [0., 2.]}], "cells": cells}
    states = [dict(segment_index=0, progress_m=float(y), root_xyz_m=[0., float(y), .25],
                   support_z_m=0., covered=True) for y in np.linspace(0, 2, 101)]
    s = np.sqrt(.5)
    camera = {"position_m": [0., 0., .25], "orientation_wxyz": [s, -s, 0., 0.]}
    row = dict(index=0, camera_pose=camera, camera_intrinsics=[[64., 0., 64.], [0., 64., 64.], [0., 0., 1.]])
    return nav, states, row


def test_inside_cell_boundaries_disappear_but_a_leg_hole_keeps_its_rim():
    _, rails = _shell([box(0., 1.1), box(.9, 2.)])
    # No crossbar at either end of the 20 cm overlap.
    across = np.abs(rails[:, 1, 0]-rails[:, 0, 0]) > .1
    assert set(rails[across, 0, 1]) == {0., 2.}
    _, rails = _shell([box(0., .8), box(1.2, 2.), box(.8, 1.2, x0=.1), box(.8, 1.2, x1=-.1)])
    inner = np.isclose(np.abs(rails[:, 0, 0]), .1) & (np.abs(rails[:, 1, 1] - rails[:, 0, 1]) > .3)
    assert inner.sum() == 4  # Two sides of the hole, each with top and bottom.


def test_only_touching_treads_have_a_riser():
    faces, _ = _shell([box(0, 1.), box(1., 2., z=.05)])
    assert any(np.ptp(p[:, 2]) > .04 for p in faces[0])
    separated, _ = _shell([box(0., .99), box(1., 2., z=.05)])
    assert all(np.ptp(p[:, 2]) < 1.e-8 for p in separated[0])


def test_foreground_depth_occludes_shell_and_guide_without_mutating_inputs():
    nav, states, row = recording(box(.4, 2.))
    saved = deepcopy((nav, states, row))
    view = CorridorOverlay(nav, states)
    rgb = np.full((128, 128, 3), 160, np.uint8)
    depth = np.full((128, 128), 10., np.float32)
    visible = view.render(rgb, depth, row)
    assert (visible[:, :, 0] > 220).any()  # Warm guide.
    assert (visible[:, :, 1] > 210).any()  # Bright edge.
    assert np.array_equal(view.render(rgb, depth, row), visible)
    depth[:, :70] = .2
    partial = view.render(rgb, depth, row)
    assert np.all(partial[:, :65] == 160)
    assert np.array_equal(partial[:, 76:], visible[:, 76:])
    assert np.all(view.render(rgb, np.full_like(depth, .1), row) == 160)
    assert (nav, states, row) == saved and np.all(rgb == 160)
    with pytest.raises(ValueError, match="optical depth"):
        view.render(rgb, depth[1:], row)
    with pytest.raises(ValueError, match="index"):
        view.render(rgb, depth, dict(row, index=-1))


def test_smoothing_suppresses_gait_jitter_without_bridging_gaps():
    nav, states, _ = recording(box(0., .99), box(1.01, 2.))
    for i, row in enumerate(states):
        row["root_xyz_m"][0] = .009*np.sin(i*.75)
    view = CorridorOverlay(nav, states)
    y = view._s
    before = np.interp(y, [r["progress_m"] for r in states], [r["root_xyz_m"][0] for r in states])
    assert np.max(abs(view._path[:, 0] - before)) <= .025
    assert np.std(view._path[:, 0]) < np.std(before)
    assert not view._links[y.searchsorted(1.)-1]
    states[25]["covered"] = False
    view = CorridorOverlay(nav, states)
    assert not view._links[y.searchsorted(.5)-1]


def test_stationary_uncovered_frame_and_end_of_recording_are_supported():
    nav, rows, row = recording(box(0., 2.))
    rgb = np.zeros((128, 128, 3), np.uint8)
    depth = np.ones((128, 128), np.float32)
    CorridorOverlay(nav, rows).render(rgb, depth, dict(row, index=100))
    rows[0].update(covered=False, support_z_m=None)
    view = CorridorOverlay(nav, rows[:1])
    assert not view._links.size and not view._arrows.size
    assert view.render(rgb, depth, row).shape == rgb.shape


def test_return_flight_hidden_until_the_landing_and_window_does_not_shrink_mid_turn():
    nav, states, _ = recording(box(0., 2.))
    nav["segments"] = [dict(cell_ids=["0"], progress_range_m=[.5*i, .5*(i+1)]) for i in range(4)]
    nav["landing_turns"] = [{"segment_range": [1, 3], "environment_cell_id": "landing"}]
    for row in states:
        row["segment_index"] = min(int(2*row["progress_m"]), 3)
    view = CorridorOverlay(nav, states)
    assert view._visible_range(0, 0.) == (0, 3, 1.5)
    assert view._visible_range(1, .5)[:2] == (1, 4)
    assert view._visible_range(2, 1.)[:2] == (1, 4)
    assert view._visible_range(3, 1.5)[:2] == (3, 4)
    assert CorridorOverlay(nav, states, .2)._visible_range(0, 0.) == (0, 1, .2)
    nav.pop("landing_turns")
    assert CorridorOverlay(nav, states)._visible_range(0, 0.)[:2] == (0, 4)


def test_landing_draws_only_highest_coincident_roof_rim():
    low, high = box(0., 1.), box(.4, 1.4)
    high[4:, 2] += .08
    _, rails = _shell([low, high], [[0, 1]])
    across = np.abs(rails[:, 1, 1] - rails[:, 0, 1]) > .01
    lower = rails[across & np.isclose(rails[:, 0, 2], .5)]
    upper = rails[across & np.isclose(rails[:, 0, 2], .58)]
    assert len(lower) == len(upper) == 2
    assert lower[:, :, 1].max() == pytest.approx(.4, abs=.001)
    assert upper[:, :, 1].min() == pytest.approx(.4, abs=.001)
    assert upper[:, :, 1].max() == pytest.approx(1.4, abs=.001)
