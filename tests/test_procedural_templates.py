import pytest
from pydantic import ValidationError

from legoscene.procedural.models import ProceduralConfig
from legoscene.procedural.templates import generate_objects


def request(kind="table", parameters=None, placement=None):
    return {"id": "test_object", "type": kind, "parameters": parameters or {},
            "placement": placement or {"floor": 1, "room_id": "main", "position_xy_m": [3, 3]}}


def test_table_parts_and_functional_dimensions_are_consistent():
    config = ProceduralConfig(objects=[request(parameters={"clear_height_m": .35, "opening_width_m": .8})])
    item = generate_objects(config)[0]
    assert len(item.parts) == 5
    assert item.dimensions_m == pytest.approx((.92, 1.2, .41))
    assert item.passages[0].dimensions_m == pytest.approx((.8, 1.2, .35))
    assert item.support_surfaces[0].z_m == pytest.approx(.41)
    assert item.position_m is None
    for leg in item.parts[1:]:
        assert leg.center_m[2] + leg.dimensions_m[2] / 2 == pytest.approx(.35)


def test_sampling_is_reproducible_and_keeps_resolved_parameters():
    spec = request(parameters={"clear_height_m": {"range": [.3, .5]}, "depth_m": {"choices": [1, 1.5]}})
    first = ProceduralConfig(seed=42, objects=[spec])
    assert generate_objects(first) == generate_objects(first)
    item = generate_objects(first)[0]
    assert .3 <= item.parameters["clear_height_m"] <= .5
    assert item.parameters["depth_m"] in [1, 1.5]
    assert generate_objects(ProceduralConfig(seed=43, objects=[spec])) != generate_objects(first)


def test_multiple_placements_generate_distinct_instances():
    placement = [{"floor": 1, "room_id": "main", "position_xy_m": [x, 3]} for x in [2, 5]]
    items = generate_objects(ProceduralConfig(objects=[request("box", placement=placement)]))
    assert [item.id for item in items] == ["test_object_0", "test_object_1"]


@pytest.mark.parametrize("kind", ["box", "threshold"])
def test_solid_templates_have_one_part_and_top_support(kind):
    placement = {"room_id": "main", "door_id": "entry"} if kind == "threshold" else None
    item = generate_objects(ProceduralConfig(objects=[request(kind, placement=placement)]))[0]
    assert len(item.parts) == 1 and not item.passages
    assert item.support_surfaces[0].z_m == item.dimensions_m[2]


@pytest.mark.parametrize("parameters", [
    {"height_m": .5}, {"clear_height_m": -1}, {"depth_m": {"range": [2, 1]}},
    {"depth_m": {"choices": []}}, {"depth_m": float("nan")},
])
def test_invalid_parameters_are_rejected(parameters):
    with pytest.raises((ValidationError, ValueError)):
        generate_objects(ProceduralConfig(objects=[request(parameters=parameters)]))


def test_table_rejects_impossible_leg_geometry():
    with pytest.raises(ValueError, match="depth"):
        generate_objects(ProceduralConfig(objects=[request(parameters={"depth_m": .1, "leg_thickness_m": .1})]))


def test_invalid_types_duplicate_ids_and_placement_modes_are_rejected():
    for objects in ([request("log")], [request(), request()],
                    [request("threshold")], [request(placement={"room_id": "main", "door_id": "entry"})],
                    [request(placement={"room_id": "main", "position_xy_m": [1, 2], "door_id": "entry"})]):
        with pytest.raises(ValidationError):
            ProceduralConfig(objects=objects)
