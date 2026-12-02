"""Real RTX checks for camera axes, metric depth, occlusion and instance-proxy targets."""

import argparse
import os
from pathlib import Path
import sys
import traceback

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / ".cache" / "isaac-python"))


def run_checks(app, output):
    import math
    import numpy as np
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Usd, UsdGeom, UsdLux
    from legoscene.assets.artvip import file_hash
    from legoscene.navigation.config import CameraConfig
    from legoscene.navigation.observations import CAMERA_PATH, goal_visibility, observation_renderer
    from legoscene.scene.common import save_json
    from legoscene.scene.usd import cube, material

    asset = Usd.Stage.CreateNew(str(output / "asset.usda"))
    root = UsdGeom.Xform.Define(asset, "/Asset")
    asset.SetDefaultPrim(root.GetPrim())
    cube(asset, "/Asset/Body", (0, 0, .5), (1, 1, 1), material(asset, "/Asset/Red", (1, 0, 0)), collision=False)
    asset.GetRootLayer().Save()
    source = output / "scene.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    target = UsdGeom.Xform.Define(stage, "/World/Target")
    target.AddTranslateOp().Set((2, 0, 3))
    target.GetPrim().GetReferences().AddReference(str(output / "asset.usda"))
    target.GetPrim().SetInstanceable(True)
    mat = material(stage, "/World/Grey", (.5, .5, .5))
    wall = cube(stage, "/World/Wall", (1, 0, 3.5), (.1, 3, 2), mat, collision=False)
    UsdGeom.Imageable(wall.GetPrim()).MakeInvisible()
    cube(stage, "/World/Floor", (0, 0, 2.9), (10, 10, .2), mat, collision=False)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(500)
    stage.GetRootLayer().Save()
    checksum = file_hash(source)
    context = omni.usd.get_context()
    assert context.open_stage(str(source))
    omni.timeline.get_timeline_interface().stop()
    stage = context.get_stage()
    config = CameraConfig(offset_m=(.15, 0, .25))
    outcomes = {}
    with observation_renderer(app, stage, config) as capture:
        front = capture([0, 0, 3, 0])
        result, mask = goal_visibility(front["segmentation"], "/World/Target", config.resolution, 64)
        assert result["target_visible"] and result["visible_pixels"] > 1000, result
        center_depth = float(np.median(front["depth"][110:114, 110:114]))
        assert abs(center_depth - 1.35) < .01, center_depth
        assert front["camera_pose"]["position_m"] == [.15, 0, 3.25]
        Image.fromarray(front["rgb"]).save(output / "visible.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / "visible_mask.png")
        outcomes["visible"] = {**result, "center_depth_m": center_depth}
        behind = capture([0, 0, 3, math.pi])
        result, _ = goal_visibility(behind["segmentation"], "/World/Target", config.resolution, 64)
        assert not result["target_visible"] and result["visible_pixels"] == 0, result
        assert not np.array_equal(front["rgb"], behind["rgb"]), "Camera buffers did not update with rotation"
        outcomes["behind_camera"] = result
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/Wall")).MakeVisible()
        blocked = capture([0, 0, 3, 0])
        result, _ = goal_visibility(blocked["segmentation"], "/World/Target", config.resolution, 64)
        assert not result["target_visible"] and result["visible_pixels"] == 0, result
        blocked_depth = float(np.median(blocked["depth"][110:114, 110:114]))
        assert abs(blocked_depth - .8) < .01, blocked_depth
        Image.fromarray(blocked["rgb"]).save(output / "occluded.png")
        outcomes["occluded"] = {**result, "center_depth_m": blocked_depth}
    assert not stage.GetPrimAtPath(CAMERA_PATH)
    assert file_hash(source) == checksum
    save_json(output / "checks.json", {"passed": True, "source_unchanged": True, "cases": outcomes})
    print("[PASS] visible instanced target; target behind camera; wall occlusion; metric depth; source unchanged", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    sys.argv = [sys.argv[0], "--portable-root", str(output / "runtime")]
    app = SimulationApp({
        "headless": True, "renderer": "RayTracedLighting", "multi_gpu": False, "active_gpu": 0,
        "width": 224, "height": 224, "create_new_stage": False, "fast_shutdown": True, "enable_crashreporter": False,
        "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/fsWatcherEnabled=false",
                       f"--/rtx/shaderDb/shaderCachePath={project_root / '.cache/isaac-shaders/shadercache'}",
                       f"--/rtx/shaderDb/driverShaderCachePath={project_root / '.cache/isaac-shaders/nv_shadercache'}"],
    })
    try:
        run_checks(app, output)
    finally:
        if sys.exc_info()[1] is not None:
            traceback.print_exception(*sys.exc_info())
            (output / "failure.txt").write_text(str(sys.exc_info()[1]) + "\n")
            sys.stderr.flush()
            os._exit(1)
        app.close()


if __name__ == "__main__":
    main()
