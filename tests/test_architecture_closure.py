import json
import random

import pytest
from shapely.affinity import rotate, scale, translate
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom

from legoscene.assets.config import GeometryConfig
from legoscene.scene import usd
from legoscene.scene.structure import build_structure


MATERIALS = {
    "floor": {"color": [.5, .4, .3], "roughness": .6},
    "wall": {"color": [.9, .9, .9], "roughness": .8},
}


def scenes_for(polygon, settings, floors=2, height=3):
    plan = {"boundary": {"polygon": list(polygon.exterior.coords)[:-1]}, "edges": [],
            "nodes": [{"id": "main", "type": "main", "polygon": list(polygon.exterior.coords)[:-1]}]}
    scenes = []
    for index in range(floors):
        scene = build_structure(plan, wall_height=height - settings.floor_thickness_m
                                - settings.ceiling_thickness_m, wall_thickness=settings.wall_thickness_m)
        scene.update(floor_index=index + 1, elevation_m=index * height, floor_height_m=height)
        scenes.append(scene)
    return scenes


def structural_section(stage, z):
    """Read actual mesh faces, keeping polygon holes rather than using bounding boxes."""
    cache = UsdGeom.XformCache()
    polygons = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or not any(
            part in path for part in ("/Structure/wall_", "/Structure/Junctions/", "/Structure/SlabEdges/")
        ):
            continue
        matrix = cache.GetLocalToWorldTransform(prim)
        mesh = UsdGeom.Mesh(prim)
        points = [matrix.Transform(Gf.Vec3d(p)) for p in mesh.GetPointsAttr().Get()]
        if not min(p[2] for p in points) < z < max(p[2] for p in points):
            continue
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        start = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = Polygon([(points[i][0], points[i][1]) for i in indices[start:start + count]])
            if face.area > 1e-12:
                polygons.append(face)
            start += count
    return unary_union(polygons)


def assert_covered(expected, actual):
    assert expected.difference(actual.buffer(1e-5)).area < 1e-8


def test_rectangle_has_no_corner_or_interfloor_gap(tmp_path):
    settings = GeometryConfig()
    polygon = box(0, 0, 16, 12)
    scenes = scenes_for(polygon, settings)
    output = usd.export_scene(scenes, None, settings, tmp_path / "scene.usda", MATERIALS)
    stage = Usd.Stage.Open(output)
    expected = polygon.boundary.buffer(.06, join_style=2)
    for z in (-.075, 1, 2.8, 2.9, 4, 5.8):
        assert_covered(expected, structural_section(stage, z))


@pytest.mark.parametrize("seed", range(32))
def test_closure_across_shapes_rotations_thicknesses_and_floors(tmp_path, seed):
    rng = random.Random(seed)
    shapes = [
        box(0, 0, 8, 6),
        Polygon([(0, 0), (8, 0), (8, 3), (4, 3), (4, 7), (0, 7)]),
        Polygon([(0, 0), (9, 0), (9, 8), (6, 8), (6, 3), (3, 3), (3, 8), (0, 8)]),
        Polygon([(0, 0), (10, 0), (1, 6)]),
    ]
    polygon = shapes[seed % len(shapes)]
    polygon = scale(polygon, rng.uniform(.8, 2), rng.uniform(.8, 2))
    polygon = translate(rotate(polygon, rng.uniform(-180, 180)), rng.uniform(-20, 20), rng.uniform(-20, 20))
    settings = GeometryConfig(wall_thickness_m=rng.uniform(.06, .4),
                              floor_thickness_m=rng.uniform(.1, .3), ceiling_thickness_m=rng.uniform(.08, .2))
    height = rng.uniform(2.8, 4)
    scenes = scenes_for(polygon, settings, floors=1 + (seed // 4) % 4, height=height)
    output = usd.export_scene(scenes, None, settings, tmp_path / "scene.usda", MATERIALS)
    stage = Usd.Stage.Open(output)
    expected = polygon.boundary.buffer(settings.wall_thickness_m / 2, join_style=2)
    for scene in scenes:
        elevation, clear = scene["elevation_m"], scene["wall_height"]
        assert_covered(expected, structural_section(stage, elevation + clear / 2))
        assert_covered(expected, structural_section(stage, elevation + clear + settings.ceiling_thickness_m / 2))
    report = json.loads((tmp_path / "scene.validation.json").read_text())
    assert report["architecture"]["passed"]


def test_wall_junctions_keep_windows_doors_and_open_connections_clear(tmp_path):
    settings = GeometryConfig()
    plan = {"boundary": {"polygon": [[0, 0], [8, 0], [8, 6], [0, 6]]}, "edges": [], "nodes": [
        {"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 6], [0, 6]]},
        {"id": "office", "type": "Entities", "polygon": [[4, 0], [8, 0], [8, 6], [4, 6]]},
    ]}
    scene = build_structure(plan, wall_height=2.75, wall_thickness=.12)
    scene.update(floor_index=1, elevation_m=0, floor_height_m=3)
    shared = next(w for w in scene["walls"] if len(w["rooms"]) == 2)
    shared["openings"] = [{"center_m": 3, "width_m": 6, "height_m": 2.75, "connection_type": "open"}]
    window = next(w for w in scene["walls"] if w["segment"] == [[0, 0], [4, 0]])
    window["openings"] = [{"kind": "windows", "center_m": 2, "width_m": 1.2,
                           "height_m": 1.2, "sill_m": .9, "center_xy_m": [2, 0], "id": "window"}]
    door = next(w for w in scene["walls"] if len(w["rooms"]) == 1 and all(p[0] == 8 for p in w["segment"]))
    door["openings"] = [{"kind": "doors", "connection_type": "door", "center_m": 3,
                         "width_m": 1, "height_m": 2.1, "center_xy_m": [8, 3], "id": "door"}]
    output = usd.export_scene([scene], None, settings, tmp_path / "scene.usda", MATERIALS)
    solid = structural_section(Usd.Stage.Open(output), 1.5)
    assert solid.intersection(box(1.5, -.05, 2.5, .05)).area < 1e-8
    assert solid.intersection(box(3.95, 1, 4.05, 5)).area < 1e-8
    assert solid.intersection(box(7.95, 2.6, 8.05, 3.4)).area < 1e-8
    assert_covered(box(3.99, -.04, 4.01, .04), solid)


@pytest.mark.parametrize("removed", ["Junctions", "SlabEdges"])
def test_export_rejects_missing_architectural_closure(tmp_path, monkeypatch, removed):
    original = usd.extruded_mesh

    def omit(stage, path, *args, **kwargs):
        if f"/Structure/{removed}/" not in path:
            return original(stage, path, *args, **kwargs)

    monkeypatch.setattr(usd, "extruded_mesh", omit)
    settings = GeometryConfig()
    output = tmp_path / "scene.usda"
    with pytest.raises(ValueError, match="USD validation failed"):
        usd.export_scene(scenes_for(box(0, 0, 8, 6), settings), None, settings, output, MATERIALS)
    assert not output.exists()
    report = json.loads(output.with_suffix(".validation.json").read_text())
    assert not report["passed"] and not report["architecture"]["passed"]


@pytest.mark.parametrize("invalid", ["elevation", "boundary", "height"])
def test_export_rejects_misaligned_floor_stack(tmp_path, invalid):
    settings = GeometryConfig()
    scenes = scenes_for(box(0, 0, 8, 6), settings)
    if invalid == "elevation":
        scenes[1]["elevation_m"] += .2
    elif invalid == "boundary":
        scenes[1]["boundary"] = {"polygon": list(box(0, 0, 9, 6).exterior.coords)}
    else:
        scenes[0]["wall_height"] = 3.1
    with pytest.raises(ValueError, match="floor|Floor"):
        usd.export_scene(scenes, None, settings, tmp_path / "scene.usda", MATERIALS)


@pytest.mark.parametrize("hole", [
    {"center_m": 0, "width_m": 1, "height_m": 1},
    {"center_m": 1, "width_m": 1, "height_m": 4},
])
def test_export_rejects_openings_outside_wall(tmp_path, hole):
    settings = GeometryConfig()
    scenes = scenes_for(box(0, 0, 8, 6), settings, floors=1)
    scenes[0]["walls"][0]["openings"] = [hole]
    with pytest.raises(ValueError, match="Opening outside wall"):
        usd.export_scene(scenes, None, settings, tmp_path / "scene.usda", MATERIALS)
