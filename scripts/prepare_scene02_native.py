"""Make native LegoScene floor/asset metadata for the existing scene_02 USD."""
import argparse
import json
import math
import re
from pathlib import Path

from pxr import Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdUtils


def prepare(scene, prepared, legacy, output):
    scene, prepared, legacy, output = map(lambda path: Path(path).resolve(), (scene, prepared, legacy, output))
    source = Usd.Stage.Open(str(scene))
    transforms = UsdGeom.XformCache()
    output.mkdir(parents=True)
    path = output / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = [str(scene)]
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.DefinePrim("/World/RaycastMesh", "Mesh").GetReferences().AddReference(
        str(prepared), Sdf.Path("/World/RaycastMesh"))
    assets = {}
    for index in (1, 2):
        current = f"/World/Floor_{index}"
        metadata = json.loads((legacy / f"floor_{index}.json").read_text())
        source_rooms = metadata["rooms"]
        candidates = metadata["floor_objects"] + metadata["wall_objects"] + metadata["small_objects"]
        rooms = []
        elevations = []
        for room_index, room in enumerate(source_rooms):
            room_id = room["id"]
            room_type = room["roomType"]
            rooms.append({"id": room_id, "type": room_type,
                          "vertices": [[float(p["x"]), float(p["z"])] for p in room["floorPolygon"]]})
            if room_type.lower() in ("stair", "elevator"):
                continue
            old_path = f"{current}/Floors/{room_id}"
            old = source.GetPrimAtPath(old_path)
            mesh = UsdGeom.Mesh(old)
            if not mesh or not old.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"Missing static support mesh: {old_path}")
            transform = transforms.GetLocalToWorldTransform(old)
            elevations.append(max(transform.Transform(p)[2] for p in mesh.GetPointsAttr().Get()))
            new = stage.DefinePrim(f"{current}/Structure/Room_{room_index}/Floor", "Mesh")
            new.GetReferences().AddReference(str(scene), old.GetPath())
            # Original floor still renders; this single replacement carries collision.
            UsdGeom.Imageable(new).CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI(stage.OverridePrim(old_path)).CreateCollisionEnabledAttr(False)

        elevation = float(round(elevations[0], 6))
        if not all(math.isclose(elevation, value, abs_tol=1e-6) for value in elevations):
            raise ValueError(f"Floor {index} is non-horizontal")
        objects = []
        for old in source.GetPrimAtPath(f"{current}/Objects").GetChildren():
            refs = old.GetMetadata("references")
            if not refs or not refs.GetAddedOrExplicitItems():
                continue
            refs = refs.GetAddedOrExplicitItems()
            asset_id = Path(refs[0].assetPath).stem
            old_xyz = transforms.GetLocalToWorldTransform(old).ExtractTranslation()

            def error(rec):
                p = rec["position"]
                return math.dist(old_xyz, (p["x"], p["z"], p["y"] + elevation))

            matches = [rec for rec in candidates if rec["assetId"] == asset_id and error(rec) < .01]
            if not matches:
                continue
            rec = min(matches, key=error)
            object_name = old.GetName()
            name = Tf.MakeValidIdentifier(rec["roomId"] + "_" + object_name)
            new = stage.DefinePrim(f"{current}/Objects/{name}", "Xform")
            new.GetReferences().AddReference(str(scene), old.GetPath())
            new.SetInstanceable(True)
            stage.OverridePrim(old.GetPath()).SetActive(False)
            category = re.sub(r"-[0-9].*$", "", rec.get("object_name", rec["id"].split(" (")[0])).replace("_", " ").strip()
            assets.setdefault(asset_id, {"asset_id": asset_id, "usd_path": Path(refs[0].assetPath).name,
                                        "display_name": category, "category": category,
                                        "category_source": "upstream", "source": "legacy_scene_02",
                                        "source_license": "unknown"})
            objects.append({"roomId": rec["roomId"], "object_name": object_name, "assetId": asset_id})
        floor_meta = {"floor_index": index, "elevation_m": elevation, "rooms": rooms, "floor_objects": objects}
        (output / f"floor_{index}.json").write_text(json.dumps(floor_meta, indent=2) + "\n")
        print(f"Floor {index}: {len(rooms)} rooms, {len(objects)} target instances, z={elevation} m")

    stage.GetRootLayer().Save()
    unresolved = UsdUtils.ComputeAllDependencies(str(path))[2]
    if unresolved:
        raise ValueError(f"Unresolved USD dependencies: {unresolved}")
    asset_root = legacy.parent / "isaac_usd/assets"
    (output / "assets.json").write_text(json.dumps({"source_root": str(asset_root), "assets": list(assets.values())}, indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--legacy", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(prepare(args.scene, args.prepared, args.legacy, args.output))
