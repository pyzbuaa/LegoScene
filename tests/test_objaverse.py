import copy
import gzip
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from legoscene.assets import AssetCatalog, AssetQuery
from legoscene.assets.config import load_asset_catalog
from legoscene.assets.objaverse import ObjaverseThorCatalog, annotation_size
from legoscene.assets.objaverse_retrieval import ObjaverseThorRetriever
from legoscene.assets.objaverse_usd import convert_thor_asset, load_thor_asset, thor_transform
from legoscene.assets.features import CLIP_MODEL, CLIP_PRETRAINED, SBERT_MODEL


class QueryEncoder:
    metadata = {"clip_model": CLIP_MODEL, "clip_pretrained": CLIP_PRETRAINED, "sbert_model": SBERT_MODEL}

    device = "cpu"

    def clip_tokenizer(self, queries):
        import torch
        return torch.tensor([[1., 0.] for _ in queries])

    @property
    def clip_model(self):
        from types import SimpleNamespace
        return SimpleNamespace(encode_text=lambda tokens: tokens)

    @property
    def sbert_model(self):
        from types import SimpleNamespace
        import torch
        return SimpleNamespace(encode=lambda queries, **kwargs: torch.tensor([[1., 0.] for _ in queries]))

    def encode_queries(self, texts):
        return np.array([[1., 0.]], dtype=np.float32), np.array([[1., 0.]], dtype=np.float32)


def write_features(folder, uids, cosines=(.5, .4, .1), texts=None):
    folder.mkdir(exist_ok=True)
    images = np.array([[[x, np.sqrt(1 - x*x)]] * 3 for x in cosines], dtype=np.float32)
    images[0] *= 2  # MANSION normalizes upstream image features at load time.
    if texts is None:
        texts = [[.6, .8]] * len(uids)
    for name, key, values in (("clip_features.pkl", "img_features", images),
                              ("sbert_features.pkl", "text_features", np.array(texts, dtype=np.float32))):
        with (folder / name).open("wb") as stream:
            pickle.dump({"uids": uids, key: values}, stream)


@pytest.fixture
def thor_assets(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    vertices = [{"x": x, "y": y, "z": z} for x, y, z in (
        (-1, 0, -.25), (1, 0, -.25), (1, 0, .25), (-1, 0, .25),
        (-1, .75, -.25), (1, .75, -.25), (1, .75, .25), (-1, .75, .25),
    )]
    mesh = {"vertices": vertices, "triangles": [0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6],
            "uvs": [{"x": 0, "y": 0}] * 8, "yRotOffset": 90,
            "physicalProperties": {"isKinematic": False, "useGravity": True}}
    annotations = {}
    for uid in ("table-a", "table-b", "chair"):
        folder = root / uid
        folder.mkdir()
        with gzip.open(folder / (uid + ".pkl.gz"), "wb") as stream:
            pickle.dump(mesh, stream)
        annotations[uid] = {"category": "chair" if uid == "chair" else "table",
                            "description": None, "description_auto": "wooden furniture",
                            "onFloor": True, "size": [50, 200, 75], "scale": .01,
                            "pose_z_rot_angle": 22, "onObject": True}
    metadata = tmp_path / "annotations.json.gz"
    with gzip.open(metadata, "wt", encoding="utf-8") as stream:
        json.dump(annotations, stream)
    write_features(tmp_path / "features", list(annotations))
    return root, metadata, mesh


def test_catalog_loads_annotations_without_converting_and_config_resolves_paths(tmp_path, thor_assets):
    root, metadata, _ = thor_assets
    config = tmp_path / "scene.json"
    config.write_text(json.dumps({"assets": {"source": "Objaverse-THOR", "root": "raw",
                                            "metadata": metadata.name}}))
    catalog = load_asset_catalog(config)
    assert isinstance(catalog, ObjaverseThorCatalog)
    assert isinstance(catalog.retriever, ObjaverseThorRetriever)
    assert catalog.retriever.encoder is None
    assert not catalog.records and not (tmp_path / "assets").exists()
    assert catalog.inventory_summary() == [
        {"category": "chair", "mount": "FLOOR", "count": 1},
        {"category": "table", "mount": "FLOOR", "count": 2}]
    with pytest.raises(ValueError, match="prepare_run"):
        catalog.search(AssetQuery(category="table"))


def test_objaverse_requires_upstream_features_not_artvip_index(tmp_path, thor_assets):
    root, metadata, _ = thor_assets
    artvip = tmp_path / "artvip-features"
    artvip.mkdir()
    (artvip / "artvip.features.json").write_text("{}")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"assets": {"source": "Objaverse-THOR", "root": str(root),
                                          "metadata": str(metadata), "features": str(artvip)}}))
    with pytest.raises(FileNotFoundError, match="clip_features.pkl"):
        load_asset_catalog(path)


def test_unity_rotation_handedness_and_clockwise_faces():
    transform = thor_transform(90)
    np.testing.assert_allclose(transform @ [0, 0, 1], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(transform @ [0, 1, 0], [0, 0, 1], atol=1e-12)
    triangle = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0]]) @ transform.T
    assert np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])[2] < 0
    assert np.linalg.det(transform) == pytest.approx(-1)


def test_conversion_measures_geometry_without_reapplying_annotation_scale(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    root, metadata, _ = thor_assets
    catalog = ObjaverseThorCatalog(metadata, root)
    catalog.prepare_run(tmp_path / "run")
    hits = catalog.search(AssetQuery(category="table", mount="FLOOR", limit=1))
    record = hits[0].record
    assert len(catalog.records) == 1
    assert record.dimensions_m == pytest.approx((.5, 2, .75))
    assert record.description == "wooden furniture"
    assert record.category_source == "upstream" and record.source_license == "unknown"
    assert record.dimension_source == "MEASURED"
    assert record.checks == {"dependencies": "PASSED", "geometry": "PASSED"}
    stage = Usd.Stage.Open(str(catalog.resolve_usd(record.asset_id)))
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert not any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in stage.Traverse())
    visual = stage.GetPrimAtPath("/Asset/Visual")
    assert UsdPhysics.MeshCollisionAPI(visual).GetApproximationAttr().Get() == "none"
    saved = AssetCatalog.from_json(catalog.root / "manifest.json")
    assert saved.resolve_usd(record.asset_id) == catalog.resolve_usd(record.asset_id)
    assert json.loads((catalog.root / record.asset_id / "annotation.json").read_text())["scale"] == .01


def test_thor_front_supports_paired_chairs_and_wall_placeholder(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    from shapely.geometry import box
    from legoscene.assets.config import PlacementConfig
    from legoscene.scene.attachments import place_wall_objects
    from legoscene.scene.placement.floor_objects import FloorObjectGenerator
    from types import SimpleNamespace
    from legoscene.scene.objects.metadata import catalog_database
    from legoscene.scene.placement.pipeline import apply_floor

    root, metadata, _ = thor_assets
    catalog = ObjaverseThorCatalog(metadata, root)
    catalog.prepare_run(tmp_path / "run")
    objects = []
    for name, uid in (("desk-0", "table-a"), ("chair-0", "chair")):
        record = catalog.prepare_asset(uid)
        assert record.placement_metadata.functional_front_axis == "+Y"
        assert record.placement_metadata.front_source == "mansion_thor_zero_yaw"
        assert record.placement_metadata.front_review_status == "UNREVIEWED"
        objects.append({"object_name": name, "location": "floor",
                        "dimensions_m": list(record.dimensions_m),
                        "front_axis": record.placement_metadata.functional_front_axis})
    room = {"id": "office", "vertices": [[0, 0], [8, 0], [8, 8], [0, 8]]}
    polygon = box(0, 0, 8, 8)
    native = {"rooms": [{**room, "roomType": "office", "floorPolygon": [
        {"x": x, "y": 0, "z": z} for x, z in room["vertices"]]}], "doors": [], "windows": [],
              "open_walls": {"openWallBoxes": [], "segments": []},
              "selected_objects": {"office": {"floor": [("desk-0", "table-a"), ("chair-0", "chair")]}},
              "object_selection_plan": {"office": {}}, "debug_artifacts_dir": str(tmp_path / "temp")}
    generator = FloorObjectGenerator(SimpleNamespace(database=catalog_database(catalog)),
                                     lambda prompt: "desk-0 | middle\nchair-0 | paired, desk-0")
    native["floor_objects"] = generator.generate_objects(native)
    for obj in objects:
        obj["roomId"] = "office"
    result = apply_floor({"selected_objects": objects}, native)["floor_objects"]
    assert {p["object_name"] for p in result} == {"desk-0", "chair-0"}

    class LLM:
        def chat(self, messages):
            pytest.fail("Disabled wall placement must not call the LLM")

    scene = {"wall_height": 3, "wall_thickness": .12, "walls": [
        {"id": "wall", "segment": [[0, 0], [8, 0]], "rooms": ["office"], "openings": []}]}
    wall_object = {**objects[0], "object_name": "clock-0", "location": "wall"}
    wall = place_wall_objects(scene, room, [wall_object], [], LLM(), tmp_path / "wall", PlacementConfig())
    assert wall == []
    assert not (tmp_path / "wall").exists()


def test_resume_supplies_thor_front_without_overwriting_reviewed_front(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    root, metadata, _ = thor_assets
    catalog = ObjaverseThorCatalog(metadata, root)
    catalog.prepare_run(tmp_path / "run")
    old = catalog.prepare_asset("table-a")
    old.placement_metadata.functional_front_axis = None
    old.placement_metadata.front_source = "unknown"
    reviewed = catalog.prepare_asset("chair")
    reviewed.placement_metadata = reviewed.placement_metadata.model_copy(update={
        "functional_front_axis": "-X", "front_source": "manual", "front_review_status": "CONFIRMED"})
    catalog.save_manifest()

    resumed = ObjaverseThorCatalog(metadata, root)
    resumed.prepare_run(tmp_path / "run")
    assert resumed.get("table-a").placement_metadata.functional_front_axis == "+Y"
    assert resumed.get("table-a").placement_metadata.front_source == "mansion_thor_zero_yaw"
    assert resumed.get("chair").placement_metadata == reviewed.placement_metadata


def test_static_collision_parts_are_preserved(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    root, _, mesh = thor_assets
    mesh = copy.deepcopy(mesh)
    mesh["colliders"] = [{"vertices": mesh["vertices"], "triangles": mesh["triangles"]}] * 2
    path = root / "table-a" / "test.json"
    path.write_text(json.dumps(mesh))
    converted = convert_thor_asset(path, tmp_path / "converted")
    stage = Usd.Stage.Open(str(converted))
    assert not stage.GetPrimAtPath("/Asset/Visual").HasAPI(UsdPhysics.CollisionAPI)
    parts = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(parts) == 2
    for prim in parts:
        assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
        assert UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"


def test_conversion_orients_each_face_to_its_transformed_normals(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    points = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (2, 0, 0), (2, 0, 1), (3, 0, 0)]
    data = {"vertices": [dict(zip("xyz", point)) for point in points],
            "triangles": [0, 1, 2, 3, 5, 4],
            "normals": [{"x": 0, "y": 1, "z": 0}] * 6}
    source = tmp_path / "mesh.json"
    source.write_text(json.dumps(data))
    stage = Usd.Stage.Open(str(convert_thor_asset(source, tmp_path / "converted")))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/Visual"))
    points = np.array(mesh.GetPointsAttr().Get())
    triangles = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    normals = np.array(mesh.GetNormalsAttr().Get())
    faces = points[triangles]
    geometric = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    assert np.all((geometric * normals[triangles].mean(axis=1)).sum(axis=1) > 0)
    assert mesh.GetDoubleSidedAttr().Get()


def test_legacy_conversion_is_upgraded_without_reconverting(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    root, metadata, _ = thor_assets
    catalog = ObjaverseThorCatalog(metadata, root)
    catalog.prepare_run(tmp_path / "run")
    record = catalog.prepare_asset("chair")
    path = catalog.resolve_usd(record.asset_id)
    stage = Usd.Stage.Open(str(path))
    stage.GetDefaultPrim().ClearCustomDataByKey("legoscene:conversion_version")
    UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/Visual")).GetDoubleSidedAttr().Set(False)
    stage.GetRootLayer().Save()
    old_hash = record.content_hash
    catalog.prepare_asset("chair")
    assert UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/Visual")).GetDoubleSidedAttr().Get()
    assert record.content_hash != old_hash
    assert record.content_hash == json.loads((catalog.root / "manifest.json").read_text())["assets"][0]["content_hash"]








def test_texture_packaging_and_smoothness_conversion(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    from PIL import Image
    from pxr import Usd, UsdShade, UsdUtils

    root, _, mesh = thor_assets
    folder = root / "table-a"
    Image.new("RGB", (4, 4), (150, 60, 30)).save(folder / "albedo.png")
    Image.new("RGBA", (4, 4), (64, 0, 0, 200)).save(folder / "metallic.png")
    mesh.update(albedoTexturePath="/obsolete/build/albedo.png",
                metallicSmoothnessTexturePath="/obsolete/build/metallic.png")
    path = folder / "test.json"
    path.write_text(json.dumps(mesh))
    converted = convert_thor_asset(path, tmp_path / "converted")
    shutil.rmtree(root)
    stage = Usd.Stage.Open(str(converted))
    assert not UsdUtils.ComputeAllDependencies(str(converted))[2]
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Asset/Material/diffuseColor"))
    assert shader.GetInput("file").Get().path == "textures/albedo.png"
    with Image.open(converted.parent / "textures/roughness.png") as image:
        assert image.getpixel((0, 0)) == 55


@pytest.mark.parametrize("suffix", [".json", ".json.gz", ".pkl.gz"])
def test_supported_serialized_mesh_formats(tmp_path, suffix):
    path = tmp_path / ("mesh" + suffix)
    if suffix == ".pkl.gz":
        with gzip.open(path, "wb") as stream:
            pickle.dump({"vertices": []}, stream)
    else:
        opener = gzip.open if suffix.endswith(".gz") else open
        with opener(path, "wt") as stream:
            json.dump({"vertices": []}, stream)
    assert load_thor_asset(path) == {"vertices": []}


def test_failed_asset_is_reported_and_next_candidate_is_used(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    root, metadata, mesh = thor_assets
    mesh["triangles"] = [0, 1, 99999]
    with gzip.open(root / "table-a/table-a.pkl.gz", "wb") as stream:
        pickle.dump(mesh, stream)
    catalog = ObjaverseThorCatalog(metadata, root)
    catalog.prepare_run(tmp_path / "run")
    hits = catalog.search(AssetQuery(category="table", limit=1))
    assert [hit.record.asset_id for hit in hits] == ["table-b"]
    assert "table-a" in json.loads((catalog.root / "conversion_failures.json").read_text())
    assert not (catalog.root / "table-a").exists()
    assert not list(catalog.root.glob(".convert-*"))


def test_only_a_bounded_number_of_candidates_is_converted(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    root, metadata, _ = thor_assets
    catalog = ObjaverseThorCatalog(metadata, root)
    catalog.prepare_run(tmp_path / "run")
    assert not catalog.search(AssetQuery(limit=1, max_dimensions_m=(.01, .01, .01)))
    assert len(catalog.records) == 2


def test_new_runs_reconvert_and_same_scene_reuses_its_own_assets(tmp_path, thor_assets, monkeypatch):
    pytest.importorskip("pxr")
    from legoscene.assets import objaverse

    root, metadata, _ = thor_assets
    original = objaverse.convert_thor_asset
    converted = []

    def convert(source, output):
        converted.append(output)
        return original(source, output)

    monkeypatch.setattr(objaverse, "convert_thor_asset", convert)
    catalog = ObjaverseThorCatalog(metadata, root)
    catalog.prepare_run(tmp_path / "one")
    catalog.prepare_asset("table-a")
    catalog.prepare_asset("table-a")
    resumed = ObjaverseThorCatalog(metadata, root)
    resumed.prepare_run(tmp_path / "one")
    resumed.prepare_asset("table-a")
    catalog.prepare_run(tmp_path / "two")
    catalog.prepare_asset("table-a")
    assert len(converted) == 2 and converted[0] != converted[1]


@pytest.mark.parametrize("annotation", [{"size": None}, {"thor_metadata": None},
                                         {"size": [0, 1, 2]}, {"size": [None, 2, 3]}])
def test_missing_or_invalid_upstream_size_is_optional(annotation):
    assert annotation_size(annotation) is None


def test_selection_layout_export_and_portable_dependencies(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics, UsdUtils
    from legoscene.assets.config import SceneConfig
    from legoscene.pipeline.state import PipelineState, Resources, make_config
    from legoscene.scene.pipeline import layout_scene_objects, select_scene_objects
    from legoscene.scene.structure import build_structure
    from legoscene.scene.usd import export_scene

    root, metadata, _ = thor_assets
    run = tmp_path / "run"
    scene = build_structure({"boundary": {"polygon": [[0, 0], [6, 0], [6, 5], [0, 5]]},
        "nodes": [{"id": "office", "type": "Entities", "polygon": [[0, 0], [6, 0], [6, 5], [0, 5]]}],
        "edges": []}, wall_height=3, wall_thickness=.12)
    scene.update(floor_index=1, elevation_m=0, floor_height_m=3.25)
    needs = {"desk": {"description": "wooden furniture", "location": "floor", "size": [50, 200, 75],
                      "quantity": 2, "variance_type": "same", "placement_type": "single",
                      "paired_with": None, "objects_on_top": []}}
    responses = [needs, needs,
                 {"desk": {"chosen_option_index": 0}},
                 "desk-0 | edge\ndesk-1 | edge"]

    class LLM:
        def chat(self, messages):
            response = responses.pop(0)
            return response if isinstance(response, str) else json.dumps(response)

    catalog = ObjaverseThorCatalog(metadata, root)
    catalog.retriever = ObjaverseThorRetriever(catalog, tmp_path / "features", encoder=QueryEncoder())
    config = SceneConfig()
    state = PipelineState(make_config("office"),
        portable={"run_dir": str(run), "scenes": [scene], "requirement": "office"},
        resources=Resources(llm=LLM(), assets=catalog, scene_config=config))
    native = {"query": "office", "rooms": [{**room, "floorPolygon": [
        {"x": x, "y": 0, "z": z} for x, z in room["vertices"]]} for room in scene["rooms"]],
        "doors": [], "windows": [], "open_walls": {"segments": [], "openWallBoxes": []}, "wall_height": 3}
    (run / "floor_1").mkdir(parents=True)
    (run / "floor_1/structure.json").write_text(json.dumps(native))
    import torch
    torch.manual_seed(73)
    select_scene_objects(state)
    scene = state.portable["scenes"][0]
    assert not (run / "floor_1/rooms/office/asset_category_matches.json").exists()
    assert len(scene["selected_objects"]) == 2
    assert len(catalog.records) == 1
    catalog.retriever = None  # Saved selection layout must not load feature tensors or encoders.
    layout_scene_objects(state)
    scene = state.portable["scenes"][0]
    assert not responses and len(scene["floor_objects"]) == 2
    path = export_scene([scene], catalog, config.geometry, run / "scene.usda",
                        {"floor": {"color": [.5, .5, .5], "roughness": .6},
                         "wall": {"color": [.8, .8, .8], "roughness": .8}})
    assert "@assets/table-a/model.usdc@" in Path(path).read_text()
    moved = tmp_path / "moved"
    shutil.copytree(run, moved)
    shutil.rmtree(run)
    shutil.rmtree(root)
    relocated = moved / "scene.usda"
    assert not UsdUtils.ComputeAllDependencies(str(relocated))[2]
    stage = Usd.Stage.Open(str(relocated))
    assert sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in stage.Traverse()) >= 2


def semantic_retriever(tmp_path, thor_assets, **kwargs):
    root, metadata, _ = thor_assets
    catalog = ObjaverseThorCatalog(metadata, root)
    return ObjaverseThorRetriever(catalog, tmp_path / "features", encoder=QueryEncoder(), **kwargs)


def test_upstream_three_views_max_and_raw_sbert_dot(tmp_path, thor_assets):
    retriever = semantic_retriever(tmp_path, thor_assets)
    retriever.image_features[0] = [[0, 1], [.5, np.sqrt(.75)], [0, 1]]
    retriever.text_features[0] = [2, 0]  # Do not normalize SBERT embeddings.
    result = retriever.rank("wooden desk", AssetQuery())
    assert [item["asset_id"] for item in result] == ["table-a", "table-b"]
    assert result[0]["clip_score"] == pytest.approx(50)
    assert result[0]["text_score"] == pytest.approx(2)
    assert result[0]["score"] == pytest.approx(52)
    assert result[0]["best_view_id"] == "upstream_1"
    assert not retriever.catalog.records


def test_upstream_clip_threshold_precedes_sbert_and_size_reranking(tmp_path, thor_assets):
    retriever = semantic_retriever(tmp_path, thor_assets)
    retriever.text_features[2] = [1000, 1]
    retriever.catalog.annotations["table-a"]["size"] = [300, 300, 300]
    result = retriever.rank("desk", AssetQuery(target_dimensions_m=(.5, 2, .75)))
    assert [item["asset_id"] for item in result] == ["table-b", "table-a"]
    assert result[1]["size_penalty"] == pytest.approx(10 * (2.5 + 2.25 + 1) / 3)


@pytest.mark.parametrize("invalid", ["uids", "duplicates", "shape", "zero", "nan"])
def test_bad_upstream_feature_files_are_rejected(tmp_path, thor_assets, invalid):
    path = tmp_path / "features/clip_features.pkl"
    with path.open("rb") as stream:
        data = pickle.load(stream)
    if invalid == "uids":
        data["uids"] = list(reversed(data["uids"]))
    elif invalid == "duplicates":
        data["uids"][0] = data["uids"][1]
    elif invalid == "shape":
        data["img_features"] = data["img_features"][:, 0]
    elif invalid == "zero":
        data["img_features"][0] = 0
    else:
        data["img_features"][0] = np.nan
    with path.open("wb") as stream:
        pickle.dump(data, stream)
    with pytest.raises(ValueError):
        semantic_retriever(tmp_path, thor_assets)


def test_upstream_full_ranking_precedes_limit_and_skips_unavailable_assets(tmp_path, thor_assets):
    retriever = semantic_retriever(tmp_path, thor_assets)
    retriever.image_features[2] = [.9, np.sqrt(.19)]
    hits = retriever.rank("office chair", AssetQuery(limit=1))
    assert hits[0]["asset_id"] == "chair" and len(hits) == 3
    del retriever.catalog.annotations["chair"]
    assert retriever.rank("office chair", AssetQuery(limit=1))[0]["asset_id"] == "table-a"


def test_upstream_installation_flags_can_allow_floor_and_wall(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    retriever = semantic_retriever(tmp_path, thor_assets)
    retriever.catalog.annotations["table-a"]["onWall"] = True
    retriever.catalog.prepare_run(tmp_path / "run")
    hits = retriever.search("wall-mounted desk", AssetQuery(mount="WALL", limit=1))
    assert [hit.record.asset_id for hit in hits] == ["table-a"]
    assert hits[0].record.placement_metadata.mount == "WALL"
    assert retriever.catalog.get("table-a").placement_metadata.mount == "FLOOR"


def test_upstream_semantic_conversion_failure_uses_next_ranked_candidate(tmp_path, thor_assets):
    pytest.importorskip("pxr")
    root, _, mesh = thor_assets
    mesh["triangles"] = [0, 1, 99999]
    with gzip.open(root / "table-a/table-a.pkl.gz", "wb") as stream:
        pickle.dump(mesh, stream)
    retriever = semantic_retriever(tmp_path, thor_assets)
    retriever.catalog.prepare_run(tmp_path / "run")
    hits = retriever.search("wooden desk", AssetQuery(limit=1))
    assert [hit.record.asset_id for hit in hits] == ["table-b"]
    assert hits[0].clip_score == pytest.approx(40)


@pytest.mark.parametrize("invalid", ["nan", "dimension", "model"])
def test_upstream_query_encoder_must_match_models_and_feature_dimensions(tmp_path, thor_assets, invalid):
    retriever = semantic_retriever(tmp_path, thor_assets)
    if invalid == "model":
        retriever.encoder.metadata = {"clip_model": "another-model"}
    else:
        retriever.encoder.encode_queries = lambda texts: (
            np.array([[np.nan, 0]]) if invalid == "nan" else np.ones((1, 3)), np.array([[1., 0.]]))
    with pytest.raises(ValueError, match="encoder|embedding"):
        retriever.rank("office chair", AssetQuery())


def test_upstream_scores_and_order_match_mansion_reference(tmp_path, thor_assets):
    import ast
    import os

    torch = pytest.importorskip("torch")
    reference_root = Path(os.getenv("MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")))
    path = reference_root / "generation/objaverse_retriever.py"
    if not path.is_file():
        pytest.skip("MANSION reference checkout is not available")
    tree = ast.parse(path.read_text())
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ObjathorRetriever")
    scope = {"torch": torch, "F": torch.nn.functional,
             "get_bbox_dims": lambda record: dict(zip("xyz", annotation_size(record)))}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), scope)
    reference = scope["ObjathorRetriever"].__new__(scope["ObjathorRetriever"])
    retriever = semantic_retriever(tmp_path, thor_assets)
    retriever.catalog.annotations["table-a"]["size"] = [100, 100, 100]
    reference.clip_features = torch.from_numpy(retriever.image_features)
    reference.sbert_features = torch.from_numpy(retriever.text_features)
    reference.asset_ids = retriever.asset_ids
    reference.database = retriever.catalog.annotations
    reference.use_text = True

    class Clip:
        def encode_text(self, texts):
            return torch.tensor([[1., 0.]])

    class Sbert:
        def encode(self, *args, **kwargs):
            return torch.tensor([[1., 0.]])

    reference.clip_model, reference.sbert_model = Clip(), Sbert()
    reference.clip_tokenizer = lambda texts: texts
    expected = reference.compute_size_difference([50, 200, 75], reference.retrieve(["desk"], threshold=28))
    actual = retriever.rank("desk", AssetQuery(target_dimensions_m=(.5, 2, .75)))
    assert [hit["asset_id"] for hit in actual] == [uid for uid, score in expected]
    assert [hit["score"] for hit in actual] == pytest.approx([score for uid, score in expected], abs=1e-5)
