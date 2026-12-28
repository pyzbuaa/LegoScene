"""Geometric tests for floor-connected volumes. No simulator or USD required."""

import json
from itertools import product

import numpy as np
import pytest
import shapely as sh
from scipy.spatial import ConvexHull

from legoscene.navigation.spatial.io import seal
from legoscene.navigation.spatial.passage_clearance import (
    annotate_passage,
    label_passage,
    passage_sections,
)


def solid(name, x, y, z):
    vertices = np.asarray(list(product(x, y, z)), float)
    return {
        "path": name,
        "triangles": vertices[ConvexHull(vertices).simplices],
        "low": vertices.min(0),
        "high": vertices.max(0),
        "closed": True,
    }


def slab(z=0.6):
    return solid("/Table/Hulls/top", (-1, 1), (-1, 1), (z, z + 0.03))


def height(cells, x, y):
    p = np.array([x, y, 1])
    return min(
        (
            np.array(c["roof_plane"]) @ p - c["floor_z_m"]
            for c in cells
            if sh.Polygon(c["footprint_xy_m"]).covers(sh.Point(x, y))
        ),
        default=None,
    )


def build(objects, ground=0, prior=()):
    cells = list(passage_sections(objects, sh.box(-1, -1, 1, 1), ground, ground + 0.8, prior))
    for c in cells:
        assert all(z[2] >= ground - 1e-7 for z in c["vertices"])
        assert (np.array(c["vertices"]) @ np.array(c["A"]).T <= np.array(c["b"]) + 1e-7).all()
    return cells


def test_same_furniture_instance_does_not_flatten_its_own_beam():
    cells = build([slab(), solid("/Table/Hulls/beam", (-0.3, 0.3), (-1, 1), (0.45, 0.55))])
    assert [height(cells, x, 0.24) for x in [-0.6, 0.0, 0.6]] == pytest.approx([0.60, 0.45, 0.60])


def test_legs_and_fallen_item_do_not_create_a_false_raised_floor():
    cells = build(
        [
            slab(0.4),
            solid("/Table/Hulls/leg", (0.6, 0.8), (0.4, 0.6), (0.0, 0.4)),
            solid("/Box", (-0.7, -0.3), (-0.6, -0.4), (0.0, 0.1)),
        ]
    )
    assert height(cells, 0.7, 0.5) is None
    assert height(cells, -0.5, -0.5) is None
    assert height(cells, 0.0, 0.6) == pytest.approx(0.4)


def test_local_support_and_lower_of_two_crossing_planes():
    beam = solid("/beam", (-1, 1), (-1, 1), (3.5, 3.6))
    beam["triangles"][:, :, 2] += beam["triangles"][:, :, 0] * 0.2
    beam["low"][2] = 3.3
    beam["high"][2] = 3.8
    cells = build([slab(3.5), beam], 3.0)
    assert height(cells, -0.5, 0.1) == pytest.approx(0.4)
    assert height(cells, 0.5, 0.1) == pytest.approx(0.5)


def test_no_roof_cannot_be_reported_as_hit_and_lower_bound_does_not_fill_legs():
    prior = [{"footprint_xy_m": [[-1, -1], [1, -1], [1, 1], [-1, 1]], "height_m": 0.39}]
    objects = [solid("/leg", (-0.1, 0.1), (-0.1, 0.1), (0, 0.42))]
    assert not build(objects)
    cells = build(objects, prior=prior)
    assert height(cells, 0.3, 0.4) == pytest.approx(0.39)
    assert height(cells, 0.0, 0.0) is None
    assert all(c["source"] == "prior_lower_bound" for c in cells)
    prior[0]["height_m"] = 3.08
    assert not build(objects, prior=prior)


def test_no_robot_size_or_posture_deduction():
    cells = build([slab(0.33)])
    assert height(cells, 0.3, 0.4) == pytest.approx(0.33)


@pytest.mark.parametrize("bottom", [0.0, -0.04])
def test_single_nonconvex_closed_mesh_excludes_legs_and_ground_clutter(bottom):
    parts = [
        slab(),
        solid("/leg", (0.3, 0.5), (-0.5, 0.5), (bottom, 0.6)),
        solid("/crate", (-0.7, -0.4), (-0.2, 0.2), (bottom, 0.1)),
    ]
    faces = np.concatenate([obj["triangles"] for obj in parts])
    obj = {
        "triangles": faces,
        "closed": True,
        "path": "/Table",
        "low": faces.min(axis=(0, 1)),
        "high": faces.max(axis=(0, 1)),
    }
    prior = [{"footprint_xy_m": [[-1, -1], [1, -1], [1, 1], [-1, 1]], "height_m": 0.39}]
    cells = build([obj], prior=prior)
    assert height(cells, 0.4, 0.1) is None
    assert height(cells, -0.55, 0.1) is None
    assert height(cells, 0.0, 0.1) == pytest.approx(0.6)


def test_portable_reannotation_preserves_unobserved_states_and_rejects_misalignment():
    nav = seal(
        {
            "task": "under_table",
            "state_count": 4,
            "cells": [
                {
                    "id": "N0",
                    "support_plane": [0, 0, 0],
                    "footprint_xy_m": [[-2, -1], [2, -1], [2, 1], [-2, 1]],
                    "height_m": 0.35,
                }
            ],
            "segments": [{"segment_index": 0, "state_range": [0, 4], "cell_ids": ["N0"]}],
        }
    )
    objects = [
        solid("/Table/a", (-1, -0.1), (-1, 1), (0.42, 0.52)),
        solid("/Table/b", (0.1, 1), (-1, 1), (0.55, 0.62)),
        solid("/Table/leg", (0.3, 0.5), (-0.5, 0.5), (0.0, 0.55)),
    ]
    rows = [
        {
            "state_index": i,
            "time_s": i / 50,
            "segment_index": 0,
            "root_xyz_m": [x, 0.12, 0.3],
            "covered": True,
        }
        for i, x in enumerate([-1.4, -0.5, 0.0, 0.4])
    ]
    spec, labels = label_passage(nav, rows, objects, "/Table")
    portable = json.loads(json.dumps(spec, allow_nan=False))
    assert annotate_passage(portable, rows) == labels
    assert [l["status"] for l in labels] == [
        "outside_passage",
        "measured_clearance",
        "prior_lower_bound",
        "no_certified_column",
    ]
    assert [l["height_mask"] for l in labels] == [False, True, False, False]
    assert labels[1]["height_m"] == pytest.approx(0.42)
    assert labels[2]["height_m"] == pytest.approx(0.35)
    with pytest.raises(ValueError):
        annotate_passage(portable, rows[:-1])
    portable["segments"][0]["cell_ids"] = []
    with pytest.raises(ValueError, match="Incomplete"):
        annotate_passage(seal({k: v for k, v in portable.items() if k != "identity"}), rows)


def test_v2_table_preserves_profiles_outside_and_replaces_only_the_local_roof():
    from legoscene.navigation.spatial.environment import _cell, locate_environment
    from legoscene.navigation.spatial.navigation_corridor import (
        build_navigation_corridor,
    )
    from legoscene.navigation.spatial.passage_training import compose_training

    def cell(i, a, b, z):
        footprint = np.array([[a, -0.6], [b, -0.6], [b, 0.6], [a, 0.6]])
        return _cell(i, footprint, np.zeros(3), z, z >= 4.0)

    env = seal({"cells": [cell(0, -2.0, -0.5, 4.0), cell(1, -0.5, 0.5, 0.39), cell(2, 0.5, 2.0, 3.08)]})
    points = np.linspace([-0.8, 0.0, 0.22], [0.8, 0.0, 0.22], 33)
    ids = locate_environment(env, points)
    source = [
        {
            "state_index": i,
            "time_s": i * 0.02,
            "root_xyz_m": pos.tolist(),
            "covered": bool(group),
            "containing_cell_ids": group,
        }
        for i, (pos, group) in enumerate(zip(points, ids, strict=True))
    ]
    nav, rows = build_navigation_corridor(env, source, task="under_table")
    objects = [
        solid("/Table/left", (-0.5, -0.05), (-0.6, 0.6), (0.45, 0.5)),
        solid("/Table/right", (0.05, 0.5), (-0.6, 0.6), (0.48, 0.55)),
    ]
    slope = objects[1]
    slope["triangles"][:, :, 2] += 0.05 * slope["triangles"][:, :, 0]
    slope["high"][2] += 0.025
    passage, _ = label_passage(nav, rows, objects, "/Table")
    spec, training = compose_training(nav, rows, passage, "/Table")
    assert spec["support_jumps"] == nav["support_jumps"]
    assert spec["parameters"] == nav["parameters"]
    assert {k: v for k, v in spec["segments"][0].items() if k != "cell_ids"} == {
        k: v for k, v in nav["segments"][0].items() if k != "cell_ids"
    }
    assert all(t["covered"] for t in training)
    for r, t in zip(rows, training, strict=True):
        for key in ("support_z_m", "left_clearance_m", "right_clearance_m", "environment_cell_id"):
            assert t[key] == r[key]
        if t["height_status"] == "outside_passage":
            assert t["ceiling_z_m"] == r["ceiling_z_m"]
            assert t["ceiling_limited"] is r["ceiling_limited"]
            assert t["height_mask"] is False
    assert training[16]["height_status"] == "prior_lower_bound"
    assert training[16]["height_m"] == pytest.approx(0.39)
    assert not training[16]["ceiling_limited"] and not training[16]["height_mask"]
    assert training[20]["height_mask"] and training[20]["ceiling_limited"]
    assert training[20]["ceiling_z_m"] == pytest.approx(0.49)
    for c in spec["cells"]:
        assert "environment_cell_id" in c
        if "roof_plane" in c:
            assert c["ceiling_plane"] == c["roof_plane"]
        if c.get("source") in ("first_hit", "prior_lower_bound"):
            assert c["environment_cell_ids"]
            assert c["ceiling_limited"] is (c["source"] == "first_hit")
            assert c["clearance_is_lower_bound"] is (c["source"] == "prior_lower_bound")
    assert any(c.get("source") == "first_hit" and c["environment_cell_id"] is None for c in spec["cells"])
    restored = json.loads(json.dumps(passage))
    assert compose_training(nav, rows, restored, "/Table") == (spec, training)
