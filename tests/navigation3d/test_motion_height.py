"""CPU-only fixtures for whole-body training height and temporal alignment."""

from copy import deepcopy

import numpy as np
import pytest
from test_passage_clearance import solid

from legoscene.navigation.spatial.environment import _cell, locate_environment
from legoscene.navigation.spatial.io import identity, seal, verify_identity
from legoscene.navigation.spatial.motion_height import SCHEMA, apply_motion_height
from legoscene.navigation.spatial.navigation_corridor import build_navigation_corridor
from legoscene.navigation.spatial.passage_clearance import label_passage
from legoscene.navigation.spatial.passage_training import compose_training


def box(i=0, x=(-4.0, 4.0), level=0.0, height=3.0, slope=0.0):
    footprint = np.array([[x[0], -1.0], [x[1], -1.0], [x[1], 1.0], [x[0], 1.0]])
    return _cell(i, footprint, np.array([slope, 0.0, level]), height, False)


def recorded(points, *boxes, task="flat"):
    env = seal({"cells": list(boxes) or [box()], "max_step_m": 0.06})
    hits = locate_environment(env, points)
    labels = [
        {
            "state_index": i,
            "time_s": i * 0.02,
            "root_xyz_m": list(map(float, p)),
            "covered": bool(ids),
            "containing_cell_ids": ids,
        }
        for i, (p, ids) in enumerate(zip(points, hits, strict=True))
    ]
    return build_navigation_corridor(env, labels, task=task)


def body(n, above=0.1, below=0.3):
    return [
        {"front_m": 0.33, "rear_m": 0.39, "left_m": 0.21, "right_m": 0.21, "above_m": above, "below_m": below}
        for _ in range(n)
    ]


def run(nav, rows, fk=None, phases=None, **kwargs):
    fk = fk or body(len(rows))
    phases = phases or [None] * len(rows)
    inputs = (nav, rows, fk, phases)
    before = deepcopy(inputs)
    spec, labels = apply_motion_height(*inputs, **kwargs)
    assert inputs == before
    assert verify_identity(spec, SCHEMA) == spec
    assert spec["source_navigation_identity"] == nav["identity"]
    assert spec["segments"] == nav["segments"]
    assert len(spec["cells"]) == len(nav["cells"])
    cells = {c["id"]: c for c in spec["cells"]}
    for old, c in zip(nav["cells"], spec["cells"], strict=True):
        assert c["id"] == old["id"] and c["footprint_xy_m"] == old["footprint_xy_m"]
        vertices = np.asarray(c["vertices"])
        for container in (c, old):
            assert (vertices @ np.array(container["A"]).T <= np.array(container["b"]) + 1e-6).all()
        if c.get("source") in {"first_hit", "prior_lower_bound"}:
            assert c == old
            continue
        assert c["ceiling_plane"] == c["roof_plane"]
        k = len(vertices) // 2
        for group, plane in ((vertices[:k], c["floor_plane"]), (vertices[k:], c["roof_plane"])):
            assert group[:, 2] == pytest.approx(np.c_[group[:, :2], np.ones(k)] @ plane)
        assert np.allclose(vertices[k:, 2] - vertices[:k, 2], c["height_m"])
    for old, r in zip(rows, labels, strict=True):
        for key in (
            "time_s",
            "state_index",
            "progress_m",
            "segment_index",
            "covered",
            "root_xyz_m",
            "containing_cell_ids",
        ):
            assert r[key] == old[key]
        for key in r["containing_cell_ids"]:
            c = cells[key]
            assert (np.asarray(c["A"]) @ r["root_xyz_m"] <= np.asarray(c["b"]) + 1.0e-6).all()
        if r["height_mask"]:
            assert r["floor_z_m"] <= r["root_xyz_m"][2] + 1e-6
            assert r["ceiling_z_m"] >= r["root_xyz_m"][2] - 1e-6
            assert r["height_m"] == pytest.approx(r["ceiling_z_m"] - r["floor_z_m"])
    return spec, labels


def test_room_height_is_not_used_as_a_motion_target():
    nav, rows = recorded(np.linspace([0.0, 0.0, 0.30], [1.0, 0.0, 0.30], 51))
    spec, labels = run(nav, rows)
    assert spec["motion_height"]["tracking_room_m"] == 0.10
    assert spec["motion_height"]["airborne_bottom_margin_m"] == 0.02
    assert all(r["height_mask"] and r["height_status"] == "body_sweep" for r in labels)
    assert all(r["height_m"] == pytest.approx(0.50) and r["environment_clearance_m"] == 3 for r in labels)
    assert apply_motion_height(nav, rows, body(51), [None] * 51) == (spec, labels)


def test_adjoining_tread_uses_swept_top_even_when_root_is_on_next_tread():
    points = np.linspace([0.02, 0.0, 0.3], [0.8, 0.0, 0.4], 41)
    boxes = [box(i, (i * 0.28, (i + 1) * 0.28), i * 0.05) for i in range(3)]
    nav, rows = recorded(points, *boxes, task="upstairs")
    fk = body(len(rows))
    fk[26]["above_m"] = 0.2
    _, labels = run(nav, rows, fk)
    assert labels[0]["height_m"] == pytest.approx(points[26, 2] + 0.2 + 0.10)
    assert {r["floor_z_m"] for r in labels} == {0.0, 0.05, 0.10}
    assert all(r["height_mask"] for r in labels)


@pytest.mark.parametrize("start,end,phase", [(0.0, 0.26, "step_up"), (0.26, 0.0, "step_down")])
def test_measured_step_uses_each_real_support_and_unlabelled_jump_is_unknown(start, end, phase):
    positions = [
        [-0.15, 0.0, start + 0.3],
        [-0.02, 0.0, start + 0.3],
        [0.02, 0.0, end + 0.3],
        [0.15, 0.0, end + 0.3],
    ]
    nav, rows = recorded(positions, box(0, (-1.0, 0.0), start), box(1, (0.0, 1.0), end))
    assert len(nav["support_jumps"]) == 1
    _, labels = run(nav, rows, phases=[phase] * len(rows))
    assert [r["floor_z_m"] for r in labels] == [start, start, end, end]
    assert all(r["height_status"] == phase and r["height_mask"] for r in labels)
    _, unknown = run(nav, rows)
    assert all(not r["height_mask"] and r["height_status"] == "unverified_transition" for r in unknown)


def test_unconfirmed_motion_and_missing_air_space_never_enable_flight():
    nav, rows = recorded([[0.0, 0.0, 0.6], [0.2, 0.0, 0.9], [0.4, 0.0, 0.7]], task="jump_up")
    for phases, verified in (([None] * 3, True), (["flight"] * 3, False)):
        _, labels = run(nav, rows, phases=phases, aerial_verified=verified)
        assert not any(r["height_mask"] for r in labels)
        assert all(r["height_status"] == "unverified_transition" for r in labels)


def test_verified_airborne_window_clears_floor_and_tracks_the_whole_body():
    nav, rows = recorded([[0.0, 0.0, 0.6], [0.2, 0.0, 0.9], [0.4, 0.0, 0.7]], task="jump_up")
    spec, labels = run(nav, rows, phases=["airborne", "jump_flight", "flight"], aerial_verified=True)
    (c,) = spec["cells"]
    assert c["support_plane"] is None and not c["has_support"]
    assert c["floor_plane"][2] == pytest.approx(0.28)
    assert c["roof_plane"][2] == pytest.approx(1.10)
    assert spec["motion_height"]["tracking_room_m"] == 0.10
    assert spec["motion_height"]["airborne_bottom_margin_m"] == 0.02
    assert [r["ceiling_z_m"] for r in labels] == pytest.approx([0.8, 1.10, 0.90])
    assert all(r["height_status"] == "airborne" and r["height_mask"] and not r["has_support"] for r in labels)
    assert [r["floor_z_m"] for r in labels] == pytest.approx([0.28, 0.58, 0.38])


def test_stationary_launch_and_landing_share_xy_but_not_height():
    nav, rows = recorded([[0.0, 0.0, 0.30], [0.0, 0.0, 0.75], [0.0, 0.0, 0.3]], task="jump")
    _, labels = run(nav, rows, phases=["takeoff", "flight", "landing"], aerial_verified=True)
    assert [r["floor_z_m"] for r in labels] == pytest.approx([0.0, 0.43, 0.0])


def test_low_obstacle_clips_tracking_slack_and_masks_unsafe_poses():
    nav, rows = recorded([[0.0, 0.0, 0.3], [0.12, 0.0, 0.31]], box(height=0.41))
    fk = body(2)
    fk[-1]["above_m"] = 0.13
    spec, labels = run(nav, rows, fk)
    assert all(c["height_m"] == pytest.approx(0.41) for c in spec["cells"])
    assert labels[0]["height_mask"]
    assert not labels[1]["height_mask"] and labels[1]["height_status"] == "obstacle_conflict"


def test_gap_stays_unknown_and_repeated_xy_remains_local():
    line = np.linspace([0.0, 0.0, 0.30], [2.0, 0.0, 0.30], 101)
    nav, rows = recorded(np.vstack([line, line[::-1]]), box(0, (-1.0, 0.95)), box(1, (1.05, 3.0)))
    fk = body(len(rows))
    fk[-1]["above_m"] = 0.25
    _, labels = run(nav, rows, fk)
    assert labels[0]["height_m"] == pytest.approx(0.50)
    assert labels[-1]["height_m"] == pytest.approx(0.65)
    assert not labels[50]["height_mask"] and labels[50]["height_status"] == "uncovered"


def test_ramp_preserves_pitch_and_the_original_obstacle_limit():
    nav, rows = recorded(
        np.linspace([0.0, 0.0, 0.6], [0.6, 0.0, 0.72], 31), box(level=0.30, slope=0.20, height=0.52)
    )
    spec, labels = run(nav, rows)
    assert all(c["roof_plane"][0] == pytest.approx(0.2) for c in spec["cells"])
    assert all(0.4 <= r["height_m"] <= 0.520001 for r in labels)


def test_exact_table_volume_and_prior_are_retained_on_the_training_stream():
    owner = "/Table"
    objects = [
        solid(owner + "/Hulls/top1", (-0.3, -0.03), (-0.5, 0.5), (0.55, 0.6)),
        solid(owner + "/Hulls/top2", (0.03, 0.3), (-0.5, 0.5), (0.58, 0.6)),
    ]
    nav, rows = recorded(
        np.linspace([-0.75, 0.0, 0.28], [0.75, 0.0, 0.28], 51), box(height=0.5), task="under_table"
    )
    passage, _ = label_passage(nav, rows, objects, owner)
    original, prev = compose_training(nav, rows, passage, owner)
    _, labels = run(original, prev)
    for old, new in zip(prev, labels, strict=True):
        if old["height_status"] in {"measured_clearance", "prior_lower_bound"}:
            assert all(new[k] == v for k, v in old.items())
    assert labels[0]["height_status"] == "body_sweep"
    assert labels[0]["height_m"] == pytest.approx(0.48)
    assert labels[20]["height_m"] == pytest.approx(0.55)
    assert labels[30]["height_m"] == pytest.approx(0.58)
    assert labels[25]["height_status"] == "prior_lower_bound" and not labels[25]["height_mask"]


def test_reject_misaligned_fks():
    nav, rows = recorded([[0.0, 0.0, 0.3]])
    with pytest.raises(ValueError, match="lengths"):
        apply_motion_height(nav, rows, [], [None])
    with pytest.raises(ValueError, match="envelope"):
        apply_motion_height(nav, rows, body(1, above=np.nan), [None])


def test_opposite_side_of_segment_boundary_can_block_body_before_root():
    nav, rows = recorded(
        np.linspace([-0.65, 0.0, 0.30], [0.65, 0.0, 0.30], 51),
        box(0, (-1.0, 0.0)),
        box(1, (0.0, 1.0), height=0.37),
    )
    _, labels = run(nav, rows)
    assert labels[0]["height_mask"]
    assert labels[20]["root_xyz_m"][0] < 0
    assert not labels[20]["height_mask"] and labels[20]["height_status"] == "obstacle_conflict"


def test_overlapping_lower_tier_does_not_chop_taller_free_space():
    # The low tier extends to one side. The actual body stays in the high tier.
    base = box(0, height=0.36)
    poly = np.array([[-4.0, -0.5], [4.0, -0.5], [4.0, 0.5], [-4.0, 0.5]])
    tall = _cell(1, poly, np.zeros(3), 2.0, False)
    nav, rows = recorded(np.linspace([-0.2, 0.0, 0.30], [0.2, 0.0, 0.30], 21), base, tall)
    _, labels = run(nav, rows)
    assert all(r["height_mask"] and r["height_m"] == pytest.approx(0.50) for r in labels)


def test_low_table_side_beam_marks_fk_risk_without_changing_center_clearance():
    owner = "/Table"
    objects = [
        solid(owner + "/Hulls/top", (-0.3, 0.3), (-0.5, 0.5), (0.60, 0.7)),
        solid(owner + "/Hulls/offset", (-0.2, 0.2), (0.1, 0.5), (0.36, 0.45)),
    ]
    nav, rows = recorded(np.linspace([-0.9, 0.0, 0.30], [0.9, 0.0, 0.30], 61), box(), task="under_table")
    passage, _ = label_passage(nav, rows, objects, owner)
    nav, rows = compose_training(nav, rows, passage, owner)
    _, labels = run(nav, rows)
    assert labels[30]["body_clearance_conflict"] is True
    assert labels[30]["height_mask"] is True and labels[30]["height_m"] == pytest.approx(0.60)
    assert labels[30]["height_status"] == "measured_clearance"
    assert labels[0]["body_clearance_conflict"] is False
    assert labels[20]["body_clearance_conflict"] is True
    assert labels[17]["body_clearance_conflict"] is True
    assert labels[17]["height_mask"] is False


def test_low_table_center_hit_is_still_a_valid_environment_observation():
    owner = "/Table"
    objects = [solid(owner + "/Hulls/top", (-0.3, 0.3), (-0.5, 0.5), (0.36, 0.45))]
    nav, rows = recorded(np.linspace([-0.9, 0.0, 0.30], [0.9, 0.0, 0.30], 61), box(), task="under_table")
    passage, _ = label_passage(nav, rows, objects, owner)
    nav, rows = compose_training(nav, rows, passage, owner)
    _, labels = run(nav, rows)
    assert labels[30]["body_clearance_conflict"] is True
    assert labels[30]["height_mask"] and labels[30]["height_m"] == pytest.approx(0.36)


def test_prior_only_and_unconfirmed_contact_information_remain_unknown():
    nav, rows = recorded([[0.1, 0.0, 0.3]], box(), task="jump")
    _, states = run(nav, rows)
    assert states[0]["body_clearance_conflict"] is None


def test_explicit_two_cm_margin_reproduces_archived_training_geometry_and_rows():
    # Fingerprints captured from the integrated implementation before the
    # default changed. Metadata also participates in the sealed identity.
    nav, rows = recorded([[0.0, 0.0, 0.6], [0.2, 0.0, 0.9], [0.4, 0.0, 0.7]], task="jump_up")
    phases = ["airborne", "jump_flight", "flight"]
    old, labels = apply_motion_height(nav, rows, body(3), phases, aerial_verified=True, top_margin_m=0.02)
    assert old["motion_height"] == {
        "tracking_room_m": 0.02,
        "aerial_verified": True,
        "model": "sampled_whole_body_box",
    }
    assert old["identity"] == "adc5c0ea143b110a99a78d70b1c75cc830ed8ee558febfcd67dd0c2c8e6234b4"
    assert identity(labels) == "bbbb7ea28f6baf0427cf82a42001cede70883fd59681113634d6ad8ea0b885fd"
    default, current = run(nav, rows, phases=phases, aerial_verified=True)
    assert [r["floor_z_m"] for r in current] == [r["floor_z_m"] for r in labels]
    assert [r["ceiling_z_m"] for r in current] == pytest.approx([r["ceiling_z_m"] + 0.08 for r in labels])
    assert default["identity"] != old["identity"]


def test_new_top_margin_is_clipped_to_real_headroom_without_false_contact():
    # With a body top at 40 cm, only 6 of the requested 10 cm remain.
    nav, rows = recorded([[0.0, 0.0, 0.30], [0.20, 0.0, 0.30]], box(height=0.46))
    current, labels = run(nav, rows)
    old, old_labels = run(nav, rows, top_margin_m=0.02)
    assert current["cells"][0]["height_m"] == pytest.approx(0.46)
    assert old["cells"][0]["height_m"] == pytest.approx(0.42)
    for state, before in zip(labels, old_labels, strict=True):
        assert state["height_mask"] and state["body_clearance_conflict"] is False
        assert state["height_m"] == pytest.approx(0.46)
        assert state["environment_clearance_m"] == before["environment_clearance_m"] == pytest.approx(0.46)


def test_verified_flight_ceiling_clips_only_the_top_expansion():
    nav, rows = recorded(
        [[0.0, 0.0, 0.6], [0.2, 0.0, 0.9], [0.4, 0.0, 0.7]], box(height=1.04), task="jump_up"
    )
    spec, labels = run(nav, rows, phases=["flight"] * 3, aerial_verified=True)
    assert spec["cells"][0]["roof_plane"][2] == pytest.approx(1.04)
    assert labels[1]["ceiling_z_m"] == pytest.approx(1.04)
    assert labels[1]["floor_z_m"] == pytest.approx(0.58)
    assert labels[1]["height_mask"] and labels[1]["body_clearance_conflict"] is False
