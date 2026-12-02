import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from legoscene.assets import AssetRecord
from legoscene.assets.artvip import file_hash
from legoscene.assets import annotation
from legoscene.assets.views import FRONT_BY_VIEW, load_render_views, render_identity, view_folder


def test_render_cli_loads_cached_dependencies_without_pythonpath(tmp_path):
    import shutil
    import subprocess

    project = tmp_path / "project"
    script = project / "scripts" / "render_artvip.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / script.name, script)
    modules = {
        ".cache/isaac-python/typing_extensions.py": "cache_marker = True\n",
        "legoscene/__init__.py": "",
        "legoscene/assets/__init__.py":
            "from typing_extensions import cache_marker\nassert cache_marker\nAssetCatalog = None\n",
        "legoscene/assets/artvip.py": "file_hash = None\n",
        "legoscene/assets/views.py": "VIEW_SCHEMA = load_render_views = render_identity = view_folder = None\n",
    }
    for relative, content in modules.items():
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    # Isolated Python has neither site-packages nor PYTHONPATH; cwd differs from the project.
    result = subprocess.run([sys.executable, "-I", "-S", str(script), "--help"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--evidence-dir" in result.stdout


@pytest.fixture
def rendered_asset(tmp_path):
    from PIL import Image

    source = tmp_path / "model_chair.usda"
    source.write_text("source")
    texture = tmp_path / "texture.png"
    Image.new("RGB", (16, 16), "red").save(texture)
    record = AssetRecord(
        asset_id="chair", usd_path=source.name, display_name="Chair",
        content_hash=file_hash(source), dependencies=[source.name, texture.name],
        dimensions_m=(1, 1, 1), dimension_source="MEASURED",
        geometry_metadata={
            "source_prim_path": "/Root", "meters_per_unit": 1, "up_axis": "Z",
            "bbox_min_m": [-.5, -.5, 0], "bbox_max_m": [.5, .5, 1],
            "source_to_canonical": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        },
        placement_metadata={"functional_front_axis": "+Y", "front_source": "multiview_vlm",
                            "front_review_status": "AUTO_REVIEWED"},
        checks={"geometry": "PASSED", "dependencies": "PASSED"},
    )
    evidence_dir = tmp_path / "evidence"
    folder = view_folder(record, evidence_dir)
    folder.mkdir(parents=True)
    views = []
    for view_id in "ABCDEF":
        path = folder / f"{view_id}.png"
        Image.new("RGB", (32, 32), "blue").save(path)
        views.append({"id": view_id, "axis": FRONT_BY_VIEW.get(view_id),
                      "file": path.name, "sha256": file_hash(path)})
    (folder / "render.json").write_text(json.dumps({
        "schema_version": "legoscene.asset_views.v2", "identity": render_identity(record, tmp_path),
        "appearance": "source_materials", "views": views,
    }))
    return record, tmp_path, evidence_dir, folder


@pytest.mark.parametrize("view_id,axis", [("A", "+Y"), ("B", "-Y"), ("C", "+X"), ("D", "-X")])
def test_front_is_derived_from_view_not_model_axis(rendered_asset, monkeypatch, view_id, axis):
    import numpy as np

    record, root, evidence_dir, folder = rendered_asset
    calls = []
    class Model:
        model_name = "vision-test"
        def chat(self, messages):
            calls.append(messages)
            return json.dumps({"category": "chair", "description": "Chair", "mount": "FLOOR",
                               "reason": "The open seat is visible", "front_view_id": view_id,
                               "confidence": .95, "symmetric": False})
    monkeypatch.setattr(annotation, "mesh_triangles", lambda *args:
                        np.array([[[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]]))
    model = Model()
    result = annotation.annotate_record(record, root, model, evidence_dir)
    assert result.placement_metadata.functional_front_axis == axis
    evidence = json.loads(Path(result.annotation_evidence).read_text())
    assert evidence["front_view_id"] == view_id and evidence["functional_front_axis"] == axis
    assert len([c for c in calls[0][0]["content"] if c["type"] == "image_url"]) == 6
    annotation.annotate_record(record, root, model, evidence_dir)
    assert len(calls) == 1


@pytest.mark.parametrize("view_id,confidence", [(None, .95), ("B", .5)])
def test_unknown_or_low_confidence_clears_old_front(rendered_asset, monkeypatch, view_id, confidence):
    import numpy as np
    record, root, evidence_dir, folder = rendered_asset
    class Model:
        model_name = "vision-test"
        def chat(self, messages):
            return json.dumps({"category": "chair", "description": "Chair", "mount": "FLOOR",
                               "reason": "Uncertain", "front_view_id": view_id,
                               "confidence": confidence, "symmetric": False})
    monkeypatch.setattr(annotation, "mesh_triangles", lambda *args:
                        np.array([[[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]]))
    result = annotation.annotate_record(record, root, Model(), evidence_dir)
    assert result.placement_metadata.functional_front_axis is None
    assert result.placement_metadata.front_source == "unknown"
    assert result.placement_metadata.front_review_status == "UNREVIEWED"


@pytest.mark.parametrize("change", ["texture", "image", "matrix", "view_id"])
def test_stale_or_mislabelled_render_is_rejected(rendered_asset, change):
    record, root, evidence_dir, folder = rendered_asset
    if change == "texture":
        (root / "texture.png").write_bytes(b"changed texture")
    elif change == "image":
        (folder / "A.png").write_bytes(b"changed image")
    elif change == "matrix":
        record.geometry_metadata.source_to_canonical = (1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    else:
        path = folder / "render.json"
        data = json.loads(path.read_text())
        data["views"][0]["axis"] = "-Y"
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_render_views(record, root, evidence_dir)


def test_direct_axis_and_diagonal_front_are_rejected():
    value = {"category": "chair", "description": "Chair", "mount": "FLOOR",
             "reason": "Seat", "front_view_id": "B", "confidence": .95, "symmetric": False}
    with pytest.raises(ValueError, match="axis"):
        annotation.validate_annotation({**value, "functional_front_axis": "+Y"})
    with pytest.raises(ValueError, match="view"):
        annotation.validate_annotation({**value, "front_view_id": "E"})


def test_v1_cache_is_preserved_and_not_used(rendered_asset):
    record, root, evidence_dir, folder = rendered_asset
    old_response = folder.parent / "annotation.json"
    old_response.write_text('{"functional_front_axis":"+Y"}')
    (folder / "render.json").unlink()
    with pytest.raises(ValueError, match="render_artvip"):
        load_render_views(record, root, evidence_dir)
    assert old_response.read_text() == '{"functional_front_axis":"+Y"}'


def test_native_preview_preserves_materials_normalization_and_camera_sides(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    from PIL import Image
    from legoscene.assets.artvip import register_artvip
    from legoscene.assets.rendering import prepare_render_stage

    texture = tmp_path / "color.png"
    Image.new("RGB", (8, 8), "red").save(texture)
    (tmp_path / "control.py").write_text('raise RuntimeError("Must never execute")')
    source = tmp_path / "model_box.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, .01)
    UsdGeom.SetStageUpAxis(stage, "Y")
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    root.AddTranslateOp().Set(Gf.Vec3d(100, 200, -300))
    root.GetPrim().CreateAttribute("omni:scripting:scripts", Sdf.ValueTypeNames.AssetArray).Set([Sdf.AssetPath("control.py")])
    cube = UsdGeom.Cube.Define(stage, "/Root/Box")
    cube.GetSizeAttr().Set(2)
    cube.AddScaleOp().Set(Gf.Vec3f(50, 100, 25))
    material = UsdShade.Material.Define(stage, "/Root/Looks/Material")
    shader = UsdShade.Shader.Define(stage, "/Root/Looks/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0, 0))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    sampler = UsdShade.Shader.Define(stage, "/Root/Looks/Material/Texture")
    sampler.CreateIdAttr("UsdUVTexture")
    sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("color.png"))
    stage.GetRootLayer().Save()
    original = source.read_bytes()
    record = register_artvip(tmp_path, measure=True).assets[0]
    output = tmp_path / "previews" / "render_stage.usda"
    info = prepare_render_stage(record, tmp_path, output)
    preview = Usd.Stage.Open(str(output))
    asset = preview.GetPrimAtPath("/World/Asset")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(asset).ComputeAlignedBox()
    assert tuple(bounds.GetMin()) == pytest.approx(record.geometry_metadata.bbox_min_m)
    assert tuple(bounds.GetMax()) == pytest.approx(record.geometry_metadata.bbox_max_m)
    assert preview.GetPrimAtPath("/World/Asset/Source").GetAttribute("omni:scripting:scripts").Get() == []
    assert info["appearance"] == "source_materials" and info["material_count"] == 1
    assert info["textures"] == [str(texture)]
    assert UsdShade.MaterialBindingAPI(preview.GetPrimAtPath("/World/Asset/Source/Box")).ComputeBoundMaterial()[0]
    assert source.read_bytes() == original
    cache = UsdGeom.XformCache()
    for view in info["views"]:
        camera = UsdGeom.Camera(preview.GetPrimAtPath(view["camera"]))
        transform = cache.GetLocalToWorldTransform(camera.GetPrim())
        if view["id"] in FRONT_BY_VIEW:
            sign = 1 if view["axis"][0] == "+" else -1
            axis = 0 if view["axis"][1] == "X" else 1
            forward = transform.TransformDir(Gf.Vec3d(0, 0, -1))
            assert forward[axis] == pytest.approx(-sign)
            assert tuple(view["position_m"])[axis] * sign > 0
        assert camera.GetProjectionAttr().Get() == "orthographic"
        assert transform.TransformDir(Gf.Vec3d(0, 1, 0))[2] > 0


def test_blank_native_frame_is_rejected_before_labelling(tmp_path):
    import numpy as np
    from legoscene.assets.rendering import save_view_image
    with pytest.raises(ValueError, match="blank"):
        save_view_image(np.zeros((32, 32, 4), dtype=np.uint8), tmp_path / "A.png", "A")
    assert not (tmp_path / "A.png").exists()


def test_preview_disables_scripts_inside_instanced_parts(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom
    from legoscene.assets.artvip import register_artvip
    from legoscene.assets.rendering import prepare_render_stage

    (tmp_path / "control.py").write_text('raise RuntimeError("Must never execute")')
    part = Usd.Stage.CreateNew(str(tmp_path / "part.usda"))
    cube = UsdGeom.Cube.Define(part, "/Part")
    part.SetDefaultPrim(cube.GetPrim())
    child = UsdGeom.Cube.Define(part, "/Part/Child")
    child.GetPrim().CreateAttribute("omni:scripting:scripts", Sdf.ValueTypeNames.AssetArray).Set([Sdf.AssetPath("control.py")])
    part.GetRootLayer().Save()
    source = Usd.Stage.CreateNew(str(tmp_path / "model_instance.usda"))
    root = UsdGeom.Xform.Define(source, "/Root")
    source.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(source, 1)
    UsdGeom.SetStageUpAxis(source, "Z")
    instance = source.DefinePrim("/Root/Instance")
    instance.GetReferences().AddReference("part.usda")
    instance.SetInstanceable(True)
    source.GetRootLayer().Save()
    record = register_artvip(tmp_path, measure=True).assets[0]
    output = tmp_path / "render.usda"
    prepare_render_stage(record, tmp_path, output)
    preview = Usd.Stage.Open(str(output))
    nested = preview.GetPrimAtPath("/World/Asset/Source/Instance/Child")
    assert nested and not nested.IsInstanceProxy()
    assert nested.GetAttribute("omni:scripting:scripts").Get() == []
    assert instance.IsInstance() and child.GetPrim().GetAttribute("omni:scripting:scripts").Get()


@pytest.mark.parametrize("outcome", ["success", "asset_failure", "runtime_failure"])
def test_render_report_and_exit_status_with_isaac_51_shutdown(rendered_asset, monkeypatch, outcome):
    from legoscene.assets import AssetManifest
    from legoscene.assets.artvip import write_manifest
    from scripts import render_artvip

    record, root, evidence_dir, folder = rendered_asset
    (folder / "render.json").unlink()
    metadata = write_manifest(AssetManifest(source_root=str(root), assets=[record]), root / "measured.json")
    monkeypatch.setattr(sys, "argv", ["render_artvip.py", str(metadata), "--evidence-dir", str(evidence_dir)])
    closed = []
    configs = []
    failed = outcome != "success"
    def check_report():
        report = json.loads((evidence_dir / "render_report.json").read_text())
        assert report["failed"] == int(failed)
        assert configs[0]["fast_shutdown"] is True
        if outcome == "runtime_failure":
            assert report["issues"]["runtime"] == "RuntimeError: rendering failed"
    # Isaac Sim 5.1 has no exit_code parameter and fast shutdown exits with 0.
    def close(wait_for_replicator=True, skip_cleanup=False):
        check_report()
        assert not failed
        assert wait_for_replicator and not skip_cleanup
        closed.append(True)
    def exit_process(code):
        check_report()
        raise SystemExit(code)
    monkeypatch.setattr(render_artvip.os, "_exit", exit_process)
    app = SimpleNamespace(close=close)
    def launch(config):
        configs.append(config)
        return app
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=launch))
    def render(app, source_root, records, output, args, report):
        if outcome == "runtime_failure":
            raise RuntimeError("rendering failed")
        report["failed" if failed else "rendered"] = 1
    monkeypatch.setattr(render_artvip, "render_assets", render)
    if failed:
        with pytest.raises(SystemExit) as error:
            render_artvip.main()
        assert error.value.code == 1
    else:
        render_artvip.main()
    assert closed == ([] if failed else [True])


@pytest.mark.parametrize("empty_frames", [2, 3])
def test_render_waits_for_cpu_rgb_buffer_with_bounded_capture(rendered_asset, monkeypatch, empty_frames):
    import numpy as np
    from legoscene.assets import rendering
    from scripts import render_artvip

    record, root, evidence_dir, folder = rendered_asset
    captures = []
    detached = []
    destroyed = []
    pixels = np.zeros((64, 64, 4), dtype=np.uint8)
    pixels[:, :, 0] = 200
    pixels[:, :, 3] = 255
    def get_data(*, device):
        assert device == "cpu"
        return np.empty(0, dtype=np.uint8) if len(captures) <= empty_frames else pixels
    annotator = SimpleNamespace(attach=lambda product: None, get_data=get_data,
                               detach=lambda: detached.append(True))
    rep = SimpleNamespace(
        orchestrator=SimpleNamespace(set_capture_on_play=lambda value: None,
                                     step=lambda **kwargs: captures.append(kwargs)),
        create=SimpleNamespace(render_product=lambda *args: SimpleNamespace(destroy=lambda: destroyed.append(True))),
        annotators=SimpleNamespace(get=lambda name: annotator),
    )
    settings = SimpleNamespace(get_settings=lambda: SimpleNamespace(set=lambda *args: None))
    carb = SimpleNamespace(settings=settings)
    usd = SimpleNamespace(get_context=lambda: SimpleNamespace(open_stage=lambda path: True))
    timeline = SimpleNamespace(get_timeline_interface=lambda: SimpleNamespace(stop=lambda: None))
    omni = SimpleNamespace(replicator=SimpleNamespace(core=rep), usd=usd, timeline=timeline)
    for name, module in {"carb": carb, "carb.settings": settings, "omni": omni,
                         "omni.replicator": omni.replicator, "omni.replicator.core": rep,
                         "omni.timeline": timeline, "omni.usd": usd}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(rendering, "prepare_render_stage", lambda *args:
                        {"views": [{"id": "A", "camera": "/Camera"}]})
    monkeypatch.setattr(rendering, "save_contact_sheet", lambda folder: None)
    report = {"rendered": 0, "failed": 0, "issues": {}}
    render_artvip.render_assets(SimpleNamespace(update=lambda: None), root, [record], evidence_dir,
                               SimpleNamespace(resolution=64, settle_frames=1), report)
    assert len(captures) == 3
    assert detached == destroyed == [True]
    assert report["failed"] == int(empty_frames == 3)
    assert report["rendered"] == int(empty_frames == 2)
    assert (folder / "render.json").exists() == (empty_frames == 2)
