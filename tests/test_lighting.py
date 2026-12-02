import math
from collections import Counter

import pytest
from pydantic import ValidationError
from shapely.geometry import Point, Polygon, box

pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdLux

from legoscene.assets.config import GeometryConfig, SceneConfig
from legoscene.scene.structure import build_structure
from legoscene.scene.usd import export_scene


MATERIALS = {"floor": {"color": [.5, .4, .3], "roughness": .6},
             "wall": {"color": [.9, .9, .9], "roughness": .8}}


def export_rooms(tmp_path, boundary, rooms, lighting=None):
    plan = {"boundary": {"polygon": list(boundary.exterior.coords)[:-1]}, "nodes": rooms, "edges": []}
    scene = build_structure(plan, wall_height=2.75, wall_thickness=.12)
    scene.update(floor_index=1, elevation_m=0, floor_height_m=3)
    options = {} if lighting is None else {"lighting": lighting}
    output = export_scene([scene], None, GeometryConfig(), tmp_path / "scene.usda", MATERIALS, **options)
    return Usd.Stage.Open(output)


def test_each_room_has_downward_ceiling_lights_and_large_rooms_have_more(tmp_path):
    rooms = [
        {"id": "main", "type": "main", "polygon": list(box(0, 0, 4, 6).exterior.coords)[:-1]},
        {"id": "office", "type": "Entities", "polygon": list(box(4, 0, 12, 6).exterior.coords)[:-1]},
    ]
    stage = export_rooms(tmp_path, box(0, 0, 12, 6), rooms)
    counts = Counter()
    cache = UsdGeom.XformCache()
    polygons = {room["id"]: Polygon(room["polygon"]) for room in rooms}
    for prim in stage.Traverse():
        if not prim.IsA(UsdLux.RectLight):
            continue
        room_id = prim.GetCustomDataByKey("legoscene:room_id")
        assert room_id in polygons
        counts[room_id] += 1
        light = UsdLux.RectLight(prim)
        transform = cache.GetLocalToWorldTransform(prim)
        position = transform.ExtractTranslation()
        assert polygons[room_id].contains(Point(position[0], position[1]))
        assert 2.5 < position[2] < 2.75
        assert transform.TransformDir(Gf.Vec3d(0, 0, -1)) == Gf.Vec3d(0, 0, -1)
        assert light.GetIntensityAttr().Get() > 500
    assert counts["office"] > counts["main"] >= 1


@pytest.mark.parametrize("shape", ["L", "U", "hole"])
def test_light_panels_stay_inside_concave_rooms_and_outside_holes(tmp_path, shape):
    if shape == "L":
        polygon = Polygon([(0, 0), (10, 0), (10, 2), (2, 2), (2, 10), (0, 10)])
        boundary = polygon
        rooms = [{"id": "main", "type": "main", "polygon": list(polygon.exterior.coords)[:-1]}]
    elif shape == "U":
        polygon = Polygon([(0, 0), (10, 0), (10, 10), (8, 10), (8, 2), (2, 2), (2, 10), (0, 10)])
        boundary = polygon
        rooms = [{"id": "main", "type": "main", "polygon": list(polygon.exterior.coords)[:-1]}]
    else:
        boundary = box(0, 0, 10, 10)
        inner = box(3, 3, 7, 7)
        polygon = Polygon(boundary.exterior.coords, [inner.exterior.coords])
        rooms = [
            {"id": "main", "type": "main", "polygon": list(boundary.exterior.coords)[:-1],
             "holes": [list(inner.exterior.coords)[:-1]]},
            {"id": "office", "type": "Entities", "polygon": list(inner.exterior.coords)[:-1]},
        ]
    stage = export_rooms(tmp_path, boundary, rooms)
    lights = [prim for prim in stage.Traverse() if prim.IsA(UsdLux.RectLight)
              and prim.GetCustomDataByKey("legoscene:room_id") == "main"]
    assert len(lights) > 1
    for prim in lights:
        light = UsdLux.RectLight(prim)
        x, y, _ = UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
        half_x, half_y = light.GetWidthAttr().Get() / 2, light.GetHeightAttr().Get() / 2
        assert polygon.buffer(-.06).covers(box(x - half_x, y - half_y, x + half_x, y + half_y))


def test_lighting_configuration_controls_density_and_intensity(tmp_path):
    settings = SceneConfig.model_validate({"lighting": {"spacing_m": 2, "intensity": 2400, "sky_intensity": 120}})
    rooms = [{"id": "main", "type": "main", "polygon": list(box(0, 0, 6, 6).exterior.coords)[:-1]}]
    stage = export_rooms(tmp_path, box(0, 0, 6, 6), rooms, settings.lighting)
    lights = [UsdLux.RectLight(p) for p in stage.Traverse() if p.IsA(UsdLux.RectLight)]
    assert len(lights) == 9
    assert all(light.GetIntensityAttr().Get() == 2400 for light in lights)
    assert UsdLux.DomeLight.Get(stage, "/World/Lighting/Sky").GetIntensityAttr().Get() == 120


@pytest.mark.parametrize("values", [
    {"spacing_m": 0}, {"intensity": -1}, {"sky_intensity": -1}, {"intensity": math.nan},
])
def test_invalid_lighting_configuration_is_rejected(values):
    with pytest.raises(ValidationError):
        SceneConfig.model_validate({"lighting": values})
