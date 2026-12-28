"""Width taper regression tests for training v3 and portable replay."""
from copy import deepcopy

import numpy as np
import pytest
from test_motion_height import body, recorded
from test_navigation_corridor import build, prism
from test_passage_clearance import solid

from legoscene.navigation.spatial.io import verify_identity
from legoscene.navigation.spatial.motion_height import apply_motion_height
from legoscene.navigation.spatial.passage_clearance import label_passage
from legoscene.navigation.spatial.passage_training import compose_training
from legoscene.navigation.spatial.training_sections import refresh_sections
from legoscene.navigation.spatial.training_width import MAX_SPAN_RATE, taper_width


def check(nav, rows):
    source = refresh_sections(nav, rows)
    original = deepcopy((nav, source))
    spec, result = taper_width(nav, source)
    assert original == (nav, source)
    assert verify_identity(spec, spec["schema_version"]) == spec
    assert (spec, result) == taper_width(nav, source)
    assert refresh_sections(spec, result) == result
    old = {c["id"]: c for c in nav["cells"]}
    for c in spec["cells"]:
        parent = old[c["id"]]
        for geom in (parent, c):
            assert (np.array(c["vertices"]) @ np.array(geom["A"]).T <= np.array(geom["b"]) + 1.e-6).all()
    for r, before in zip(result, source, strict=True):
        assert r["covered"] == before["covered"]
        for key in ("height_m", "height_status", "height_mask", "root_xyz_m", "time_s", "progress_m"):
            assert r.get(key) == before.get(key)
        for side in ("left_clearance_m", "right_clearance_m"):
            if r["covered"]:
                assert 0 <= r[side] <= before[side] + 1.e-6
    return result


def test_two_centimetre_wide_spike_in_travel_direction_is_suppressed():
    points = np.linspace([-1, 0, .3], [1, 0, .3], 401)
    # The opening is wide only for a short interval between two walls.
    nav, rows = build(points, prism(0, x=(-2., -.01), y=(-.35, .35)),
                      prism(1, x=(-.01, .01), y=(-1., 1.)),
                      prism(2, x=(.01, 2.), y=(-.35, .35)))
    nav, rows = apply_motion_height(nav, rows, body(len(points)), [None]*len(points))
    labels = check(nav, rows)
    widths = np.array([r["left_clearance_m"] + r["right_clearance_m"] for r in labels])
    assert widths.min() == pytest.approx(.70, abs=1.e-6)
    assert max(widths) <= .70 + .015*MAX_SPAN_RATE
    assert max(abs(np.diff(widths))) <= .005*MAX_SPAN_RATE + 1.e-6


def test_asymmetric_opening_and_stationary_poses_preserve_the_free_side():
    points = np.repeat([[0., 0., .30]], 6, axis=0)
    nav, rows = build(points, prism(y=(-.21, .83)))
    labels = check(nav, rows)
    for r in labels:
        assert r["left_clearance_m"] == pytest.approx(.83)
        assert r["right_clearance_m"] == pytest.approx(.21)


def test_table_leg_and_height_evidence_survive_tapering():
    owner = "/Table"
    objects = [
        solid(owner + "/Hulls/top", (-.3, .3), (-.5, .5), (.52, .6)),
        solid(owner + "/Hulls/leg", (-.1, .1), (.23, .28), (0., .6)),
    ]
    nav, rows = recorded(np.linspace([-.75, 0., .3], [.75, 0., .3], 51), task="under_table")
    passage, _ = label_passage(nav, rows, objects, owner)
    spec, states = compose_training(nav, rows, passage, owner)
    result = check(spec, states)
    assert result[25]["left_clearance_m"] <= .23 + 1.e-6
    assert result[25]["height_mask"] and result[25]["height_m"] == pytest.approx(.52)


@pytest.mark.parametrize("rate", [0, -1, np.inf, np.nan, True])
def test_invalid_rate_rejected(rate):
    with pytest.raises(ValueError, match="taper rate"):
        taper_width({}, [], rate=rate)
