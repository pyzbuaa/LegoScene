import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from legoscene.assets import AssetCatalog, AssetManifest
from legoscene.assets.models import PlacementMetadata
from legoscene.assets.artvip import register_artvip
from legoscene.assets.config import GeometryConfig, PlacementConfig
from legoscene.assets.annotation import support_surfaces
from legoscene.scene.common import ask_json
from legoscene.scene.layout import footprint, navigable
from legoscene.scene.structure import build_structure, room_door_areas, validate_openings
from legoscene.scene.attachments import place_surface_objects
from legoscene.scene.vertical import add_core_access, build_vertical_geometry


@pytest.fixture
def floorplan():
    return {
        "boundary": {"polygon": [[0, 0], [8, 0], [8, 6], [0, 6]]},
        "nodes": [
            {"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 6], [0, 6]]},
            {"id": "office", "type": "Entities", "polygon": [[4, 0], [8, 0], [8, 6], [4, 6]]},
        ],
        "edges": [{"source": "main", "target": "office", "kind": "adjacent"}],
    }


def test_structure_nodes_shared_wall_once_and_preserves_area(floorplan):
    scene = build_structure(floorplan, wall_height=3, wall_thickness=0.12)
    shared = [wall for wall in scene["walls"] if len(wall["rooms"]) == 2]
    assert len(shared) == 1 and shared[0]["length_m"] == 6
    assert scene["required_connections"] == [["main", "office"]]
    assert sum(room["area"] for room in scene["rooms"]) == 48


def test_grid_vertices_do_not_split_straight_walls(floorplan):
    for node in floorplan["nodes"]:
        vertices = node["polygon"]
        node["polygon"] = [
            point
            for a, b in zip(vertices, vertices[1:] + vertices[:1])
            for point in [a, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]]
        ]
    scene = build_structure(floorplan, wall_height=3, wall_thickness=0.12)
    shared = [wall for wall in scene["walls"] if len(wall["rooms"]) == 2]
    assert len(shared) == 1 and shared[0]["length_m"] == 6


@pytest.mark.parametrize("change", ["overlap", "missing", "outside"])
def test_bad_floorplans_are_rejected(floorplan, change):
    if change == "overlap":
        floorplan["nodes"][1]["polygon"] = [[3, 0], [8, 0], [8, 6], [3, 6]]
    elif change == "missing":
        floorplan["nodes"][1]["polygon"] = [[5, 0], [8, 0], [8, 6], [5, 6]]
    else:
        floorplan["nodes"][1]["polygon"] = [[4, 0], [9, 0], [9, 6], [4, 6]]
    with pytest.raises(ValueError):
        build_structure(floorplan, wall_height=3, wall_thickness=0.12)


def opening_plan(scene):
    shared = next(wall for wall in scene["walls"] if len(wall["rooms"]) == 2)
    outside = next(
        wall for wall in scene["walls"] if wall["rooms"] == ["main"] and wall["length_m"] >= 4
    )
    return {
        "doors": [
            {
                "wall_id": wall["id"],
                "connection_type": "door",
                "width_m": 1.0,
                "center_m": wall["length_m"] / 2,
                "height_m": 2.1,
            }
            for wall in (shared, outside)
        ],
        "windows": [],
    }


def test_openings_require_actual_walls_connections_and_entrance(floorplan):
    scene = build_structure(floorplan, wall_height=3, wall_thickness=0.12)
    plan = opening_plan(scene)
    validate_openings(scene, plan, 0.225)
    plan["doors"].pop(0)
    with pytest.raises(ValueError, match="connections"):
        validate_openings(scene, plan, 0.225)
    plan = opening_plan(scene)
    plan["doors"][0]["width_m"] = 100
    with pytest.raises(ValueError, match="fit"):
        validate_openings(scene, plan, 0.225)


@pytest.mark.parametrize("vertices,segment,geometry_type,parts", [
    ([[0, 0], [5, 0], [5, 6], [0, 6]], [[0, 2], [0, 4]], "Polygon", 1),
    ([[0, 0], [5, 0], [5, 6], [0, 6], [0, 4], [1, 4], [1, 2], [0, 2]],
     [[1, 2], [1, 4]], "GeometryCollection", 1),
    ([[0, 0], [4, 0], [4, 2.5], [0, 2.5], [0, 1.5], [3, 1.5], [3, 1], [0, 1]],
     [[0, 1], [2, 1]], "MultiPolygon", 2),
])
def test_door_reserves_preserve_all_area_components(vertices, segment, geometry_type, parts):
    line = LineString(segment)
    room = Polygon(vertices)
    expected = line.buffer(0.8, cap_style="flat").intersection(room)
    assert room.is_valid and expected.geom_type == geometry_type
    scene = {"rooms": [{"id": "office", "vertices": vertices}],
             "walls": [{"id": "wall", "segment": segment}],
             "doors": [{"id": "door", "rooms": ["office"], "wall_id": "wall",
                        "center_xy_m": list(line.centroid.coords[0]), "center_m": line.length / 2,
                        "width_m": line.length, "connection_type": "open"}]}
    reserves = room_door_areas(scene, "office", depth=.8)
    assert len(reserves) == parts
    polygons = [Polygon(item["polygon"]) for item in reserves]
    assert all(item["id"] == "door" for item in reserves)
    assert all(polygon.is_valid and polygon.area > 0 and room.covers(polygon) for polygon in polygons)
    assert unary_union(polygons).symmetric_difference(expected).area == pytest.approx(0)
    if parts == 1:
        assert navigable(room, [], reserves, radius=0.225, wall_margin=0.09)


@pytest.mark.parametrize("segment", [[[0, 0], [0, 2]], [[-2, 0], [-2, 2]]])
def test_door_reserve_without_area_reports_room_and_door(segment):
    line = LineString(segment)
    scene = {"rooms": [{"id": "office", "vertices": [[0.8, 0], [4, 0], [4, 2], [0.8, 2]]}],
             "walls": [{"id": "wall", "segment": segment}],
             "doors": [{"id": "door", "rooms": ["office"], "wall_id": "wall",
                        "center_xy_m": list(line.centroid.coords[0]), "center_m": line.length / 2,
                        "width_m": line.length, "connection_type": "open"}]}
    with pytest.raises(ValueError, match="office.*door"):
        room_door_areas(scene, "office")


def portals():
    return [
        {"id": "door", "center": [0, 2], "polygon": [[0, 1.5], [1.05, 1.5], [1.05, 2.5], [0, 2.5]]}
    ]


def test_navigation_detects_blocked_exit_and_skips_when_no_doors():
    room = box(0, 0, 4, 4)
    entrances = portals() + [
        {"id": "exit", "center": [4, 2], "polygon": [[2.95, 1.5], [4, 1.5], [4, 2.5], [2.95, 2.5]]}
    ]
    barrier = {
        "object_name": "wall",
        "center_xy_m": [2, 2],
        "yaw_deg": 0,
        "front_axis": None,
        "footprint_m": list(box(1.8, 0.1, 2.2, 3.9).exterior.coords),
    }
    assert not navigable(room, [barrier], entrances, radius=0.225, wall_margin=0.09)
    assert navigable(room, [], [], radius=0.225, wall_margin=0.09)


def test_support_is_extracted_from_upward_triangles_not_bbox_top():
    triangles = np.array(
        [
            [[0, 0, 0.75], [1, 0, 0.75], [1, 1, 0.75]],
            [[0, 0, 0.75], [1, 1, 0.75], [0, 1, 0.75]],
            [[0, 0, 1.5], [0, 1, 1.5], [0, 0, 1.6]],
        ]
    )
    surfaces = support_surfaces(triangles)
    assert len(surfaces) == 1 and surfaces[0]["z_m"] == 0.75
    assert Polygon(surfaces[0]["polygon_m"]).area == 1


def test_planning_validation_repairs_and_only_reuses_identical_requests(tmp_path):
    class LLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages):
            self.calls += 1
            return "invalid" if self.calls == 1 else '{"value": 3}'

    llm = LLM()
    output = tmp_path / "plan.json"
    assert ask_json(llm, "request", output, lambda value: value["value"])["value"] == 3
    assert ask_json(llm, "request", output, lambda value: value["value"])["value"] == 3
    assert llm.calls == 2
    ask_json(llm, "changed request", output, lambda value: value["value"])
    assert llm.calls == 3


def test_invalid_cached_plan_is_repaired_with_new_validation(tmp_path):
    path = tmp_path / "plan.json"

    class LLM:
        calls = 0

        def chat(self, messages):
            self.calls += 1
            if self.calls == 1:
                return '{"value": 1}'
            assert "saved plan failed" in messages[-1]["content"]
            assert "must be 2" in messages[-1]["content"]
            return '{"value": 2}'

    llm = LLM()
    ask_json(llm, "request", path, lambda value: value["value"])

    def validate(value):
        if value["value"] != 2:
            raise ValueError("value must be 2")

    assert ask_json(llm, "request", path, validate) == {"value": 2}
    assert llm.calls == 2


def test_usd_export_uses_real_references_and_checks_normalized_bounds(tmp_path, floorplan):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    from legoscene.scene.usd import export_scene

    source = tmp_path / "assets"
    source.mkdir()
    asset = Usd.Stage.CreateNew(str(source / "model_cabinet.usda"))
    root = UsdGeom.Xform.Define(asset, "/Root")
    asset.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(asset, 1.0)
    UsdGeom.SetStageUpAxis(asset, "Z")
    cube = UsdGeom.Cube.Define(asset, "/Root/Body")
    cube.GetSizeAttr().Set(1.0)
    cube.AddTranslateOp().Set((0, 0, 0.5))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    asset.GetRootLayer().Save()
    original = (source / "model_cabinet.usda").read_bytes()
    manifest = register_artvip(source, measure=True)
    catalog = AssetCatalog(manifest, source)
    scene = build_structure(floorplan, wall_height=3, wall_thickness=0.12)
    scene.update(elevation_m=0, floor_height_m=3.25)
    record = manifest.assets[0]
    scene["floor_objects"] = [
        {
            "object_name": "cabinet-0",
            "assetId": record.asset_id,
            "roomId": "office",
            "dimensions_m": [1, 1, 1],
            "center_xy_m": [6, 3],
            "base_z_m": 0,
            "yaw_deg": 90,
        }
    ]
    output = tmp_path / "scene.usda"
    path = export_scene(
        [scene],
        catalog,
        GeometryConfig(),
        output,
        {
            "floor": {"color": [0.5, 0.4, 0.3], "roughness": 0.6},
            "wall": {"color": [0.9, 0.9, 0.9], "roughness": 0.8},
        },
    )
    stage = Usd.Stage.Open(path)
    assert stage.GetDefaultPrim().GetName() == "World"
    assert stage.GetPrimAtPath("/World/Floor_1/Objects/office_cabinet_0/Normalization/Source/Body")
    report = json.loads(output.with_suffix(".validation.json").read_text())
    assert (
        report["passed"]
        and report["instance_count"] == 1
        and not report["physics_simulation_verified"]
    )
    assert (source / "model_cabinet.usda").read_bytes() == original


def test_stairs_need_real_space_and_aligned_landing_access():
    plan = {
        "boundary": {"polygon": [[0, 0], [8, 0], [8, 8], [0, 8]]},
        "nodes": [
            {"id": "stair_1", "type": "stair", "polygon": [[0, 0], [3, 0], [3, 5], [0, 5]]},
            {
                "id": "main",
                "type": "main",
                "polygon": [[3, 0], [8, 0], [8, 8], [0, 8], [0, 5], [3, 5]],
            },
        ],
        "edges": [],
    }
    scenes = []
    settings = GeometryConfig()
    for index in (1, 2):
        scene = build_structure(plan, wall_height=2.95, wall_thickness=0.12)
        scene.update(floor_index=index, elevation_m=(index - 1) * 3.2, floor_height_m=3.2)
        add_core_access(scene, settings)
        assert scene["core_access"]["stair_1"]["allowed_wall_ids"]
        scene["doors"] = [
            {"id": "stair_door", "rooms": ["main", "stair_1"], "center_xy_m": [1.5, 5]}
        ]
        scenes.append(scene)
    build_vertical_geometry(scenes, settings)
    assert scenes[0]["vertical_validation"][0]["passed"]
    assert scenes[0]["vertical_validation"][0]["rise_m"] <= 0.18
    assert sum(p["kind"] == "tread" for p in scenes[0]["stairs_geometry"]) == 16
    core = Polygon(plan["nodes"][0]["polygon"])
    for part in scenes[0]["stairs_geometry"]:
        assert core.covers(footprint(part["dimensions"], part["center"][:2], part["yaw_deg"]))
    small = {
        "rooms": [{"id": "stair", "type": "stair", "vertices": [[0, 0], [2, 0], [2, 2], [0, 2]]}],
        "walls": [],
        "wall_thickness": 0.12,
        "floor_height_m": 3.2,
    }
    with pytest.raises(ValueError, match="requires at least"):
        add_core_access(small, settings)


def test_complete_scene_stages_with_scripted_model_and_actual_usd(tmp_path, floorplan):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    from legoscene.assets.config import SceneConfig
    from legoscene.pipeline.state import PipelineState, Resources, make_config
    from legoscene.scene.pipeline import SCENE_STAGES

    source = tmp_path / "ArtVIP"
    source.mkdir()
    asset = Usd.Stage.CreateNew(str(source / "model_cabinet.usda"))
    UsdGeom.SetStageMetersPerUnit(asset, 1.0)
    UsdGeom.SetStageUpAxis(asset, "Z")
    root = UsdGeom.Xform.Define(asset, "/Root")
    asset.SetDefaultPrim(root.GetPrim())
    cube = UsdGeom.Cube.Define(asset, "/Root/Body")
    cube.GetSizeAttr().Set(1.0)
    cube.AddTranslateOp().Set((0, 0, 0.5))
    asset.GetRootLayer().Save()
    manifest = register_artvip(source, measure=True)
    record = manifest.assets[0].model_copy(
        update={
            "annotation_evidence": "unit-test-labelled-cube",
            "placement_metadata": PlacementMetadata(mount="FLOOR"),
        }
    )
    catalog = AssetCatalog(AssetManifest(source_root=str(source), assets=[record]), source)
    needs = {
        "cabinet": {
            "description": "storage cabinet",
            "location": "floor",
            "size": [100, 100, 100],
            "quantity": 1,
            "variance_type": "same",
            "placement_type": "single",
            "paired_with": None,
            "objects_on_top": [],
        }
    }
    from types import SimpleNamespace
    from test_objaverse import QueryEncoder
    catalog.retriever = SimpleNamespace(
        arrays={"asset_ids": np.array([record.asset_id]),
                "image_features": np.array([[[1., 0.]] * 6], dtype=np.float32),
                "text_features": np.array([[1., 0.]], dtype=np.float32)},
        threshold=28, device="cpu", encoder=QueryEncoder())
    responses = [
        "main | office | doorway | single | oak",
        "office | east | fixed | (150, 120) | 1 | 90",
        {}, {}, needs, needs,
        {"cabinet": {"chosen_option_index": 0}},
        "",
        "cabinet-0 | edge",
    ]

    class LLM:
        def chat(self, messages):
            response = responses.pop(0)
            return response if isinstance(response, str) else json.dumps(response)

    plan_path = tmp_path / "floorplan.json"
    plan_path.write_text(json.dumps(floorplan))
    program = tmp_path / "building_program.json"
    program.write_text(json.dumps({"floor_height_m": 3.25}))
    state = PipelineState(
        make_config("office"),
        portable={
            "run_dir": str(tmp_path),
            "requirement": "office",
            "program_json": str(program),
            "floorplan_jsons": {1: str(plan_path)},
        },
        resources=Resources(llm=LLM(), assets=catalog, scene_config=SceneConfig()),
    )
    for name, action in SCENE_STAGES:
        state = action(state)
        if name == "objects":
            state.portable["scenes"][0]["selected_objects"][0]["objects_on_top"] = [
                {"object_name": "telephone", "quantity": 1, "variance_type": "same"}]
    assert not responses
    assert Path(state.portable["scene_usd"]).is_file()
    reports = json.loads((tmp_path / "layout_validation.json").read_text())
    assert all(report["passed"] for report in reports)
    assert len(state.portable["scenes"][0]["floor_objects"]) == 1
    assert state.portable["scenes"][0]["small_objects"] == []


def test_surface_placement_placeholder_has_no_catalog_or_input_side_effects():
    import copy
    class Catalog:
        def get(self, *args): pytest.fail("Disabled placement must not load assets")
        def search(self, *args): pytest.fail("Disabled placement must not retrieve assets")
    scene = {"small_objects": [{"object_name": "existing"}]}
    parents = [{"assetId": "desk", "objects_on_top": [{"object_name": "book", "quantity": 2}]}]
    before = copy.deepcopy((scene, parents))
    assert place_surface_objects(scene, parents, Catalog(), PlacementConfig()) == []
    assert (scene, parents) == before


def test_floorplan_export_keeps_reference_polygon_fields(tmp_path):
    from legoscene.layout.floorplan import portable_build_floorplan
    from legoscene.pipeline.state import PipelineState, make_config

    outer = [[0, 0], [8, 0], [8, 8], [0, 8]]
    hole = [[2, 2], [4, 2], [4, 4], [2, 4]]
    source = tmp_path / "layout.json"
    source.write_text(
        json.dumps(
            {
                "boundary": {"polygon": outer},
                "nodes": {
                    "main": {"polygon": outer, "holes": [hole]},
                    "storage": {"polygon": hole},
                },
            }
        )
    )
    topology = tmp_path / "topology.json"
    topology.write_text(
        json.dumps(
            {
                "nodes": [{"id": "main", "type": "main"}, {"id": "storage", "type": "Entities"}],
                "edges": [],
            }
        )
    )
    state = PipelineState(
        make_config("office"),
        portable={
            "run_dir": str(tmp_path),
            "layout_json": str(source),
            "final_json": str(source),
            "topology_json": str(topology),
        },
    )
    portable_build_floorplan(state)
    result = json.loads((tmp_path / "floorplan.json").read_text())
    assert "holes" not in result["nodes"][0]
    assert result["nodes"][0]["polygon"] == outer


@pytest.mark.parametrize("repaired", [False, True])
def test_core_planning_uses_computed_size_without_repair_fallback(tmp_path, repaired):
    from legoscene.planning.program import BuildingProgramPlanner
    from legoscene.planning.cores import run

    planner = BuildingProgramPlanner(str(tmp_path), llm=object())
    planner.layout = {
        "nodes": {"main": {"polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}},
        "total_area": 100,
    }
    prompt = planner._build_prompt("office", 2, include_materials=False)
    assert "3 by 5" not in prompt
    program = tmp_path / "program.json"
    layout = tmp_path / "boundary.json"
    layout.write_text(json.dumps(planner.layout))
    program.write_text(
        json.dumps(
            {
                "floors": [{"index": 1}, {"index": 2}],
                "vertical_connectivity": {"cores": [{"type": "stair", "x": [0, 3], "y": [0, 5]}]},
            }
        )
    )
    result = run(
        str(program),
        str(layout),
        str(tmp_path / "out"),
        llm=SimpleNamespace(chat=lambda *args, **kwargs: json.dumps({"cores": [
            {"id": "stair_1", "type": "stair", "x": [0, 2], "y": [0, 2]}
        ]}) if repaired else "invalid JSON"),
        single_output=True,
    )
    saved = json.loads(Path(result["floor_polygon_json"]).read_text())
    assert Polygon(saved["nodes"]["stair"]["polygon"]).area == 15
