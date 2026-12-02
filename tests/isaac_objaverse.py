"""Render converted real assets and verify short/tall proxies with native PhysX."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / ".cache" / "isaac-python"))


def run_checks(app, args, output):
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from shapely.geometry import box
    from legoscene.assets import AssetCatalog
    from legoscene.assets.artvip import file_hash
    from legoscene.assets.rendering import prepare_render_stage
    from legoscene.navigation.config import NavigationConfig
    from legoscene.navigation.queries import physics_queries
    from legoscene.scene.usd import extruded_mesh, material

    catalog = AssetCatalog.from_json(args.metadata)
    context = omni.usd.get_context()
    rep.orchestrator.set_capture_on_play(False)
    report = {"rendered": [], "collision": {}}
    checksums = {uid: file_hash(catalog.resolve_usd(uid)) for uid in catalog.records}
    for uid, record in catalog.records.items():
        preview = output / (uid + ".usda")
        info = prepare_render_stage(record, catalog.root, preview)
        assert context.open_stage(str(preview))
        omni.timeline.get_timeline_interface().stop()
        for _ in range(30):
            app.update()
        product = rep.create.render_product(info["views"][0]["camera"], (512, 512))
        rgb = rep.annotators.get("rgb")
        rgb.attach(product)
        try:
            for _ in range(3):
                rep.orchestrator.step(delta_time=0, rt_subframes=16, pause_timeline=True)
                pixels = np.asarray(rgb.get_data(device="cpu"))
                if pixels.size:
                    break
            assert pixels.size and pixels[:, :, :3].std() > 5, "Blank rendered asset"
            Image.fromarray(pixels).save(output / (uid + ".png"))
            report["rendered"].append(uid)
        finally:
            rgb.detach()
            product.destroy()
    context.close_stage()
    table = catalog.get(args.table_id)
    path = output / "collision.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/Physics")
    appearance = material(stage, "/World/Material", (.5, .5, .5))
    extruded_mesh(stage, "/World/Floor_1/Structure/Room_0/Floor", box(0, 0, 5, 4), -.15, 0, appearance)
    instance = UsdGeom.Xform.Define(stage, "/World/Floor_1/Objects/Table")
    instance.AddTranslateOp().Set((2.5, 2, 0))
    normalization = UsdGeom.Xform.Define(stage, str(instance.GetPath()) + "/Normalization")
    normalization.AddTransformOp().Set(Gf.Matrix4d(*table.geometry_metadata.source_to_canonical).GetTranspose())
    source = stage.DefinePrim(str(normalization.GetPath()) + "/Source", "Xform")
    source.GetReferences().AddReference(str(catalog.resolve_usd(table.asset_id)), "/Asset")
    stage.GetRootLayer().Save()
    scene = {"floor_index": 1, "elevation_m": 0, "rooms": [
        {"id": "main", "type": "main", "vertices": [[0, 0], [5, 0], [5, 4], [0, 4]]}]}
    outcomes = {}
    positions = np.linspace(1.8, 3.2, 15)
    for name, height in (("short", .3), ("tall", .8)):
        # Native USD wrappers expire when physics_queries releases the stage cache.
        stage = Usd.Stage.Open(str(path))
        config = NavigationConfig.model_validate({"agent": {"id": name,
            "collision_proxy": {"radius_m": .1, "height_m": height},
            "horizontal_margin_m": .01, "vertical_margin_m": .01}})
        with physics_queries(stage, scene, config) as queries:
            crossings = [bool(queries.is_pose_free((x, 1.2)) and queries.is_pose_free((x, 2.8))
                              and queries.is_motion_free((x, 1.2), (x, 2.8))) for x in positions]
            outcomes[name] = crossings
    assert any(outcomes["short"]), "Short proxy has no under-table crossing"
    assert not any(outcomes["tall"]), "Tall proxy passed through the tabletop"
    assert all(file_hash(catalog.resolve_usd(uid)) == checksum for uid, checksum in checksums.items())
    report["collision"] = {"x_positions": positions.tolist(), "crossings": outcomes}
    report["passed"] = True
    (output / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[PASS] asset rendering; short/tall table crossings; static collision; source unchanged", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata")
    parser.add_argument("--table-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    args.metadata = str(Path(args.metadata).resolve())
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    sys.argv = [sys.argv[0], "--portable-root", str(output / "runtime")]
    app = SimulationApp({
        "headless": True, "renderer": "RayTracedLighting", "multi_gpu": False, "active_gpu": 0,
        "width": 512, "height": 512, "create_new_stage": False, "fast_shutdown": True,
        "enable_crashreporter": False,
        "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/fsWatcherEnabled=false"],
    })
    try:
        run_checks(app, args, output)
    finally:
        if sys.exc_info()[1] is not None:
            traceback.print_exception(*sys.exc_info())
            (output / "failure.txt").write_text(str(sys.exc_info()[1]) + "\n")
            sys.stderr.flush()
            os._exit(1)
        app.close()


if __name__ == "__main__":
    main()
