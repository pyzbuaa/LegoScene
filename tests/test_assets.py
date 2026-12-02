import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from legoscene.assets import AssetCatalog, AssetManifest, AssetQuery, AssetRecord
from legoscene.assets.artvip import discover_artvip, register_artvip, write_manifest
from legoscene.assets.models import PlacementMetadata
from legoscene.pipeline import nodes
from legoscene.pipeline.state import PipelineState, make_config


def write_entry(root, relative, content="source USD"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


@pytest.fixture
def asset_root(tmp_path):
    root = tmp_path / "ArtVIP"
    write_entry(root, "Articulated_objects/wardrobe/wardrobe_1/model_wardrobe_1.usda")
    write_entry(root, "Interactive_scene/bedside_table/model_bedsidetable.usd")
    write_entry(root, "Scenes/sofa/model_sofa.usdc")
    write_entry(root, "Scenes/bed/model_bed.usdz")
    for relative in (
        ".cache/model_cache.usd", "Scenes/resource/model_mesh.usd",
        "Scenes/ORIGIN/model_source.usda", "Scenes/sofa/resource/material.usda",
        "Scenes/scene.usd", "Scenes/model_preview.png",
    ):
        write_entry(root, relative)
    return root


def test_registration_is_stable_and_only_discovers_primary_candidates(asset_root):
    manifest = register_artvip(asset_root)
    assert manifest == register_artvip(asset_root)
    assert len(manifest.assets) == 4
    assert len(discover_artvip(asset_root)) == 4
    assert {record.category for record in manifest.assets} == {"wardrobe", "bedside table", "sofa", "bed"}
    record = manifest.assets[0]
    assert record.asset_id == "artvip:" + Path(record.usd_path).with_suffix("").as_posix()
    expected_hash = hashlib.sha256((asset_root / record.usd_path).read_bytes()).hexdigest()
    assert record.content_hash == "sha256:" + expected_hash
    assert all(record.admission_status == "COLD" and record.dimensions_m is None for record in manifest.assets)
    assert all(record.placement_metadata.functional_front_axis is None for record in manifest.assets)
    assert all(record.checks["geometry"] == "NOT_CHECKED" for record in manifest.assets)


def test_unknown_and_compound_categories_are_not_guessed(tmp_path):
    write_entry(tmp_path, "unknown/model_unknown.usd")
    write_entry(tmp_path, "loft_bed_with_desk/model_bed_and_table.usd")
    assert all(record.category == "unknown" for record in register_artvip(tmp_path).assets)


def test_duplicate_entry_ids_are_rejected(tmp_path):
    write_entry(tmp_path, "model_bed.usd")
    write_entry(tmp_path, "model_bed.usda")
    with pytest.raises(ValueError, match="Duplicate asset ID"):
        register_artvip(tmp_path)


def test_registration_rejects_missing_root_and_invalid_limit(tmp_path):
    with pytest.raises(ValueError, match="directory"):
        register_artvip(tmp_path / "missing")
    with pytest.raises(ValueError, match="positive integer"):
        register_artvip(tmp_path, limit=0)


def test_catalog_roundtrip_and_root_relocation(asset_root, tmp_path):
    manifest = register_artvip(asset_root)
    path = write_manifest(manifest, tmp_path / "metadata/artvip.json")
    relocated = tmp_path / "relocated"
    asset_root.rename(relocated)
    catalog = AssetCatalog.from_json(path, root=relocated)
    record = manifest.assets[0]
    assert catalog.get(record.asset_id) == record
    assert catalog.resolve_usd(record.asset_id) == relocated / record.usd_path
    assert catalog.search(AssetQuery(category="SOFA"))[0].admitted is False
    assert catalog.search(AssetQuery(category="bedside_table"))[0].record.category == "bedside table"
    assert catalog.search(AssetQuery(include_cold=False)) == []
    with pytest.raises(ValueError, match="directory"):
        AssetCatalog.from_json(path)


def test_catalog_resolves_relative_root_from_metadata_directory(asset_root, tmp_path):
    manifest = register_artvip(asset_root)
    manifest.source_root = "../ArtVIP"
    path = write_manifest(manifest, tmp_path / "metadata/artvip.json")
    assert AssetCatalog.from_json(path).root == asset_root


@pytest.mark.parametrize("updates", [
    {"usd_path": "../model_bed.usd"}, {"usd_path": "/model_bed.usd"},
    {"usd_path": "C:\\model_bed.usd"}, {"usd_path": "image.png"},
    {"dimensions_m": [1, -2, 3], "dimension_source": "MEASURED"},
    {"dimensions_m": [1, float("nan"), 3], "dimension_source": "MEASURED"},
    {"dimensions_m": [1, float("inf"), 3], "dimension_source": "MEASURED"},
    {"dimensions_m": [1, 2, 3]}, {"dimension_source": "MEASURED"},
    {"unexpected": True},
])
def test_invalid_records_are_rejected(updates):
    data = {"asset_id": "test", "usd_path": "model_test.usd", "display_name": "test", **updates}
    with pytest.raises(ValidationError):
        AssetRecord.model_validate(data)


def test_confirmed_front_requires_evidence():
    with pytest.raises(ValidationError, match="axis and source"):
        PlacementMetadata(front_review_status="CONFIRMED")


def test_invalid_catalog_and_query_are_rejected(asset_root, tmp_path):
    manifest = register_artvip(asset_root)
    data = manifest.model_dump()
    data["assets"].append(data["assets"][0])
    with pytest.raises(ValidationError, match="unique"):
        AssetManifest.model_validate(data)
    data = manifest.model_dump()
    data["schema_version"] = "unsupported"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError):
        AssetCatalog.from_json(path)
    for query in ({"limit": 0}, {"max_dimensions_m": [1, 0, 3]}, {"mount": "UNKNOWN"}):
        with pytest.raises(ValidationError):
            AssetQuery(**query)


def test_catalog_detects_missing_files_and_symlink_escape(asset_root, tmp_path):
    manifest = register_artvip(asset_root)
    catalog = AssetCatalog(manifest, asset_root)
    record = manifest.assets[0]
    path = asset_root / record.usd_path
    path.unlink()
    with pytest.raises(FileNotFoundError):
        catalog.resolve_usd(record.asset_id)
    outside = write_entry(tmp_path, "outside.usd")
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        catalog.resolve_usd(record.asset_id)
    with pytest.raises(ValueError, match="escapes"):
        discover_artvip(asset_root)


def test_structured_retrieval_uses_allowed_orientations_tags_and_styles(tmp_path):
    records = [
        AssetRecord(asset_id="wide", usd_path="model_wide.usd", display_name="wide",
                    category="sofa", dimensions_m=(2.0, 0.8, 1.0), dimension_source="MEASURED"),
        AssetRecord(asset_id="small", usd_path="model_small.usd", display_name="small",
                    category="sofa", dimensions_m=(1.0, 0.7, 0.9), dimension_source="UPSTREAM",
                    tags=["seating"], style_tags=["modern"], placement_metadata={"mount": "FLOOR"}),
        AssetRecord(asset_id="unknown", usd_path="model_unknown.usd", display_name="unknown", category="sofa"),
        AssetRecord(asset_id="rejected", usd_path="model_bad.usd", display_name="bad", category="sofa",
                    admission_status="REJECTED"),
    ]
    catalog = AssetCatalog(AssetManifest(source_root=str(tmp_path), assets=records), tmp_path)
    assert len(catalog.search(AssetQuery(category="sofa"))) == 3
    assert catalog.search(AssetQuery(category="bed")) == []
    query = AssetQuery(category="sofa", max_dimensions_m=(0.9, 2.1, 1.0), target_dimensions_m=(0.8, 2.0, 1.0))
    hits = catalog.search(query)
    assert [hit.record.asset_id for hit in hits] == ["wide", "small"]
    assert hits[0].dimensional_status == "metadata_match" and not hits[0].admitted
    # The native orientation matches the target but cannot satisfy the maximum dimensions.
    rotated = catalog.search(query.model_copy(update={"asset_id": "wide", "target_dimensions_m": (2.0, 0.8, 1.0)}))
    assert rotated[0].score > 0
    assert catalog.search(query.model_copy(update={"allow_rotation": False})) == []
    assert catalog.search(AssetQuery(asset_id="unknown", max_dimensions_m=(10, 10, 10))) == []
    assert catalog.search(AssetQuery(asset_id="unknown"))[0].dimensional_status == "unknown"
    assert catalog.search(AssetQuery(tags=["Seating"], mount="FLOOR"))[0].record.asset_id == "small"
    assert catalog.search(AssetQuery(category="sofa", style_tags=["modern"]))[0].record.asset_id == "small"


def test_registration_limit_retains_full_root_identity(asset_root):
    assert register_artvip(asset_root, limit=1).assets == register_artvip(asset_root).assets[:1]


def test_pipeline_loads_catalog_without_usd_or_llm(asset_root, tmp_path, monkeypatch):
    write_manifest(register_artvip(asset_root), tmp_path / "artvip.json")
    config_path = tmp_path / "config/scene.json"
    config_path.parent.mkdir()
    config_path.write_text(json.dumps({"assets": {"metadata": "../artvip.json", "root": "../ArtVIP"}}))
    cfg = make_config("office", output_dir=str(tmp_path / "runs"), scene_config_path=str(config_path))
    state = nodes.portable_setup_run_from_data(PipelineState(cfg))
    assert isinstance(state.resources.assets, AssetCatalog)
    assert state.resources.assets.root == asset_root
    assert state.resources.llm is None
    monkeypatch.chdir(tmp_path)
    project_root = Path(nodes.__file__).resolve().parents[2]
    cfg.scene_config_path = os.path.relpath(config_path, project_root)
    assert nodes.portable_setup_run_from_data(PipelineState(cfg)).resources.assets.root == asset_root


def test_pipeline_asset_config_errors_are_explicit(tmp_path):
    cfg = make_config("office", output_dir=str(tmp_path), scene_config_path=str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        nodes.portable_setup_run_from_data(PipelineState(cfg))


@pytest.mark.parametrize("config", [
    [], {"assets": {}}, {"assets": {"metadata": ""}},
    {"assets": {"metadata": " "}}, {"assets": {"metadata": 42}},
    {"assets": {"metadata": "artvip.json", "root": ""}},
    {"assets": {"metadata": "artvip.json", "unexpected": True}},
    {"unexpected": True},
])
def test_invalid_scene_config_is_rejected(tmp_path, config):
    from legoscene.assets.config import load_asset_catalog

    path = tmp_path / "scene.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValidationError):
        load_asset_catalog(path)


def test_scene_config_optional_assets_and_root_fallback(asset_root, tmp_path):
    from legoscene.assets.config import load_asset_catalog

    path = write_manifest(register_artvip(asset_root), tmp_path / "artvip.json")
    config = tmp_path / "scene.json"
    config.write_text(json.dumps({"assets": {"metadata": path.name}}))
    assert load_asset_catalog(config).root == asset_root
    config.write_text("{}")
    assert load_asset_catalog(config) is None


def test_scene_config_overrides_original_asset_root(asset_root, tmp_path):
    from legoscene.assets.config import load_asset_catalog

    path = write_manifest(register_artvip(asset_root), tmp_path / "artvip.json")
    relocated = tmp_path / "relocated"
    asset_root.rename(relocated)
    config = tmp_path / "scene.json"
    config.write_text(json.dumps({"assets": {"metadata": str(path), "root": str(relocated)}}))
    catalog = load_asset_catalog(config)
    record = next(iter(catalog.records.values()))
    assert catalog.resolve_usd(record.asset_id) == relocated / record.usd_path


def test_registration_cli(asset_root, tmp_path):
    output = tmp_path / "artvip.json"
    script = Path(__file__).resolve().parents[1] / "scripts/register_artvip.py"
    result = subprocess.run([sys.executable, str(script), str(asset_root), "--output", str(output)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert len(AssetCatalog.from_json(output).records) == 4
    assert '"registered": 4' in result.stdout


def test_measurement_y_up_centimeters_and_root_transform(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    path = tmp_path / "model_box.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, "Y")
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    root.AddTranslateOp().Set(Gf.Vec3d(100, 200, -300))
    cube = UsdGeom.Cube.Define(stage, "/Root/Box")
    cube.GetSizeAttr().Set(2)
    cube.AddScaleOp().Set(Gf.Vec3f(50, 100, 25))
    stage.GetRootLayer().Save()
    original = path.read_bytes()
    record = register_artvip(tmp_path, measure=True).assets[0]
    assert record.dimensions_m == pytest.approx((1.0, 0.5, 2.0))
    geometry = record.geometry_metadata
    assert geometry.bbox_min_m == pytest.approx((-0.5, -0.25, 0))
    assert geometry.bbox_max_m == pytest.approx((0.5, 0.25, 2))
    assert geometry.meters_per_unit == 0.01 and geometry.up_axis == "Y"
    matrix = geometry.source_to_canonical
    # Source stage world-space bottom center maps exactly to the canonical origin.
    point = (100, 100, -300, 1)
    assert [sum(matrix[row * 4 + col] * point[col] for col in range(4)) for row in range(4)] == pytest.approx([0, 0, 0, 1])
    assert record.checks["geometry"] == "PASSED"
    assert record.checks["physics"] == "NOT_CHECKED"
    assert record.admission_status == "COLD"
    assert record.placement_metadata.functional_front_axis is None
    assert path.read_bytes() == original

    # Apply metadata to a real USD reference, including the authored root transform.
    assembled = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(assembled, 1.0)
    UsdGeom.SetStageUpAxis(assembled, "Z")
    normalization = UsdGeom.Xform.Define(assembled, "/Asset")
    normalization.AddTransformOp().Set(Gf.Matrix4d(*matrix).GetTranspose())
    source = assembled.DefinePrim("/Asset/Source", "Xform")
    source.GetReferences().AddReference(str(path), geometry.source_prim_path)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
        normalization.GetPrim()
    ).ComputeAlignedBox()
    assert tuple(bounds.GetMin()) == pytest.approx(geometry.bbox_min_m)
    assert tuple(bounds.GetMax()) == pytest.approx(geometry.bbox_max_m)


def test_bad_usd_measurement_is_reported_without_invented_dimensions(tmp_path):
    pytest.importorskip("pxr")
    write_entry(tmp_path, "model_broken.usda", "not a USD file")
    record = register_artvip(tmp_path, measure=True).assets[0]
    assert record.dimensions_m is None
    assert record.checks["geometry"] == "FAILED"
    assert record.issues


def test_incomplete_usd_does_not_publish_partial_dimensions(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    path = tmp_path / "model_incomplete.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Cube.Define(stage, "/Root/Existing")
    stage.DefinePrim("/Root/Missing", "Xform").GetReferences().AddReference("missing.usda")
    stage.GetRootLayer().Save()
    record = register_artvip(tmp_path, measure=True).assets[0]
    assert record.checks["dependencies"] == "FAILED"
    assert record.dimensions_m is None
