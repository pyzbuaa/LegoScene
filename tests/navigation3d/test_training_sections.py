"""Final width targets use the locally connected section of the training geometry."""

from copy import deepcopy

import numpy as np
import pytest
import shapely as sh
from test_motion_height import box, recorded
from test_passage_clearance import solid

from legoscene.navigation.spatial.passage_clearance import _prism, label_passage
from legoscene.navigation.spatial.passage_training import compose_training
from legoscene.navigation.spatial.training_sections import refresh_sections


def cell(name, y, roof=(0.0, 0.0, 1.0), floor=0.0, index=0):
    return dict(_prism(sh.box(-1.0, y[0], 1.0, y[1]), np.array(roof), floor), id=name, segment_index=index)


def row(i, ids, index=0, tangent=(1.0, 0.0)):
    return {
        "state_index": i,
        "segment_index": index,
        "covered": bool(ids),
        "containing_cell_ids": ids,
        "root_xyz_m": [0.0, 0.0, 0.30],
        "tangent_xy": list(tangent),
        "left_clearance_m": 2.0,
        "right_clearance_m": 3.0,
    }


def spec(cells, ranges=((0, 1),)):
    return {
        "cells": cells,
        "state_count": ranges[-1][1],
        "segments": [
            {
                "segment_index": i,
                "state_range": list(bounds),
                "cell_ids": [c["id"] for c in cells if c["segment_index"] == i],
            }
            for i, bounds in enumerate(ranges)
        ],
    }


def test_table_leg_ends_width_even_when_free_space_resumes_behind_it():
    owner = "/Table"
    objects = [
        solid(owner + "/Hulls/top", (-0.3, 0.3), (-0.5, 0.5), (0.52, 0.60)),
        solid(owner + "/Hulls/leg", (-0.1, 0.1), (0.23, 0.28), (0.0, 0.60)),
    ]
    nav, rows = recorded(
        np.linspace([-0.75, 0.0, 0.30], [0.75, 0.0, 0.30], 51), box(height=0.45), task="under_table"
    )
    passage, _ = label_passage(nav, rows, objects, owner)
    training, original = compose_training(nav, rows, passage, owner)
    before = deepcopy((training, original))
    labels = refresh_sections(training, original)
    assert before == (training, original)
    assert refresh_sections(training, labels) == labels
    assert labels[25]["source_left_clearance_m"] == 1.0
    assert labels[25]["source_right_clearance_m"] == 1.0
    assert labels[25]["left_clearance_m"] == pytest.approx(0.23)
    assert labels[25]["right_clearance_m"] == pytest.approx(1.0)


def test_tread_seam_and_sloping_roof_use_all_faces_at_world_root_z():
    # The roof .50 - .50*y intersects z=.30 at y=.40. A raised floor
    # excludes the far negative side, even though its XY polygon touches.
    data = spec(
        [
            cell("slope", (0.15, 0.80), (0.0, -0.5, 0.5), 0.05),
            cell("floor", (-0.20, 0.15)),
            cell("other", (-0.50, -0.20), floor=0.31),
        ]
    )
    (out,) = refresh_sections(data, [row(0, ["floor"])])
    assert out["left_clearance_m"] == pytest.approx(0.40)
    assert out["right_clearance_m"] == pytest.approx(0.20)


def test_transitive_intervals_return_visit_and_uncovered_boundary():
    data = spec(
        [
            cell("far", (0.4, 0.6)),
            cell("near", (-0.2, 0.1)),
            cell("gap", (0.61, 0.9)),
            cell("middle", (0.1, 0.4)),
            cell("back", (-0.7, 0.8), index=1),
        ],
        ((0, 1), (1, 2), (2, 3)),
    )
    rows = [row(0, ["near"], tangent=(0.0, 0.0)), row(1, ["back"], 1, (-2.0, 0.0)), row(2, [], 2)]
    labels = refresh_sections(data, rows)
    assert [(r["left_clearance_m"], r["right_clearance_m"]) for r in labels] == [
        (0.6, 0.2),
        (0.7, 0.8),
        (None, None),
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {"root_xyz_m": [0.0, 0.0, 1.5]},
        {"root_xyz_m": [50.0, 0.0, 0.3]},
        {"containing_cell_ids": ["first", "side"]},
        {"containing_cell_ids": ["unknown"]},
        {"covered": False},
        {"segment_index": 1},
        {"state_index": 12},
    ],
)
def test_reject_misaligned_geometry(bad):
    data = spec([cell("first", (-0.3, 0.1)), cell("side", (0.1, 0.6))])
    with pytest.raises(ValueError, match="membership"):
        refresh_sections(data, [dict(row(0, ["first"]), **bad)])


def test_reject_malformed_section_inputs():
    data = spec([cell("first", (-0.3, 0.1))])
    del data["cells"][0]["b"]
    with pytest.raises(ValueError, match="Malformed training"):
        refresh_sections(data, [row(0, ["first"])])
