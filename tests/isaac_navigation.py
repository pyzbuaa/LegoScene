"""Run real PhysX navigation checks with Isaac Sim's python.sh (no pytest needed)."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / ".cache" / "isaac-python"))


def fixture(output, name, *, elevation=0, rotation=0, blocked=False, whole_bbox=False):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from shapely.geometry import box
    from legoscene.procedural.models import ProceduralConfig
    from legoscene.procedural.templates import generate_objects
    from legoscene.scene.common import save_json
    from legoscene.scene.usd import cube, extruded_mesh, material

    path = output / f"{name}.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/Physics")
    appearance = material(stage, "/World/Materials/Test", (.5, .5, .5))
    extruded_mesh(stage, "/World/Floor_1/Structure/Room_0/Floor", box(0, 0, 4, 5),
                  elevation - .15, elevation, appearance)
    table = generate_objects(ProceduralConfig(objects=[{
        "id": "table", "type": "table",
        "parameters": {"clear_height_m": .6, "opening_width_m": .8, "depth_m": 1.2},
        "placement": {"room_id": "main", "position_xy_m": [2.05, 2.55]},
    }]))[0]
    root = UsdGeom.Xform.Define(stage, "/World/Floor_1/Procedural/table")
    root.AddTranslateOp().Set(Gf.Vec3d(2.05, 2.55, elevation))
    root.AddRotateZOp().Set(rotation)
    for part in table.parts:
        cube(stage, str(root.GetPath()) + "/" + part.name, part.center_m, part.dimensions_m, appearance)
    if whole_bbox:
        cube(stage, str(root.GetPath()) + "/BadWholeBBox", (0, 0, .33), table.dimensions_m, appearance)
    if blocked:
        cube(stage, "/World/Floor_1/Procedural/box/Body", (2.05, 2.55, elevation + .15), (.3, .3, .3), appearance)
    stage.GetRootLayer().Save()
    scene = {"floor_index": 1, "elevation_m": elevation,
             "rooms": [{"id": "main", "type": "main", "vertices": [[0, 0], [4, 0], [4, 5], [0, 5]]}]}
    save_json(output / f"{name}.json", scene)
    return path, scene


def run_checks(output, *, actions_only=False):
    import numpy as np
    from pxr import Usd
    from legoscene.assets.artvip import file_hash
    from legoscene.navigation.config import NavigationConfig
    from legoscene.navigation.grid import save_navigation_map
    from legoscene.navigation.action_planner import FORWARD, ActionPlannerConfig, plan_actions
    from legoscene.navigation.queries import physics_queries
    from scripts.build_navigation import generate

    cases = [("small", .15, .3, {}), ("large", .15, .8, {}),
             ("wide", .5, .3, {}), ("blocked", .15, .3, {"blocked": True}),
             ("rotated", .15, .3, {"rotation": 90}),
             ("elevated", .15, .3, {"elevation": 3}),
             ("bad_collider", .15, .3, {"whole_bbox": True})]
    if actions_only:
        cases = cases[:2]
    results = {}
    for name, radius, height, options in cases:
        path, scene = fixture(output, name, **options)
        identity = file_hash(path)
        if actions_only:
            continue
        config = NavigationConfig.model_validate({"agent": {
            "id": name, "collision_proxy": {"radius_m": radius, "height_m": height},
            "horizontal_margin_m": .02, "vertical_margin_m": .02,
        }, "navigation": {"resolution_m": .1}})
        result = generate(Usd.Stage.Open(str(path)), scene, config)
        assert file_hash(path) == identity, "Navigation must not modify input USD"
        assert result["metadata"]["collision_queries_verified"]
        assert not result["metadata"]["robot_traversal_verified"]
        folder = output / name
        folder.mkdir()
        save_navigation_map(result, folder, scene)
        data = result["occupancy"]
        center_free = bool(data[25, 20])
        assert center_free == (name in {"small", "wide", "rotated", "elevated"}), name
        edges = result["edges"]
        if name in {"small", "elevated"}:
            assert edges[17:33, 20, 1].all(), (name, data[17:34, 20].tolist(), edges[17:33, 20, 1].tolist())
        if name == "large" or name == "wide":
            assert not edges[17:33, 20, 1].all(), f"{name}: table passage must be blocked"
        if name == "rotated":
            assert edges[25, 12:28, 0].all(), "Rotated underpass must follow the table"
        if name == "elevated":
            assert np.array_equal(result["occupancy"], results["small"]["occupancy"])
            assert np.array_equal(result["edges"], results["small"]["edges"])
        results[name] = result
        print(f"[PASS] {name}: center_free={center_free}", flush=True)
    action_plans = {}
    for name, height in (("small", .3), ("large", .8)):
        stage = Usd.Stage.Open(str(output / f"{name}.usda"))
        scene = json.loads((output / f"{name}.json").read_text())
        config = NavigationConfig.model_validate({"agent": {
            "id": name, "collision_proxy": {"radius_m": .15, "height_m": height},
            "horizontal_margin_m": .02, "vertical_margin_m": .02}})
        with physics_queries(stage, scene, config) as queries:
            plan = plan_actions((2.05, 1.55), math.pi / 2,
                                [{"position_m": [2.05, 3.55, 0], "yaw_rad": math.pi / 2}],
                                queries, ActionPlannerConfig(), 6)
            assert plan["status"] == "success", (name, plan)
            assert len(plan["states"]) == len(plan["actions"]) + 1
            for a, b, action in zip(plan["states"], plan["states"][1:], plan["actions"]):
                assert queries.is_pose_free(a[:2]) and queries.is_pose_free(b[:2])
                if action == FORWARD:
                    assert queries.is_motion_free(a[:2], b[:2])
        # physics_queries verifies removal before releasing the native stage;
        # this Isaac Sim USD wrapper cannot be queried after cache.Erase().
        if name == "small":
            assert plan["distance_m"] == 2
        else:
            assert plan["distance_m"] > action_plans["small"]["distance_m"], "Large dog must detour"
        action_plans[name] = plan
        print(f"[PASS] {name} action A*: {plan['distance_m']} m, {len(plan['actions'])} actions", flush=True)
    (output / "checks.json").write_text(json.dumps({"passed": list(results), "action_plans": action_plans}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--actions-only", action="store_true", help="Run only the two action-planner scenarios")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    sys.argv = [sys.argv[0], "--portable-root", str(output / "runtime")]
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0,
                         "create_new_stage": False,
                         "fast_shutdown": True, "enable_crashreporter": False,
                         "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/fsWatcherEnabled=false"]})
    try:
        run_checks(output, actions_only=args.actions_only)
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            import traceback

            traceback.print_exc()
            (output / "failure.txt").write_text(f"{type(error).__name__}: {error}\n")
            sys.stderr.flush()
            os._exit(1)
        app.close()


if __name__ == "__main__":
    main()
