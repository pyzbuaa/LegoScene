"""Prepare a LegoScene USD for the Go2 raycaster, without editing the source scene.

Uses local usd-core, NumPy and SciPy; no simulator, model or GPU is started.
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def prepare(scene, output):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdUtils
    from legoscene.navigation.locomotion.build_corridor import collision_geometry
    from legoscene.navigation.spatial.io import file_hash, write
    scene,output=Path(scene).resolve(),Path(output).resolve()
    stage=Usd.Stage.Open(str(scene))
    if not stage or UsdGeom.GetStageUpAxis(stage)!="Z" or UsdGeom.GetStageMetersPerUnit(stage)!=1:
        raise ValueError("Go2 scene must use world Z-up coordinates and metres")
    _,_,missing=UsdUtils.ComputeAllDependencies(str(scene))
    if missing:raise ValueError(f"Unresolved USD references: {missing}")
    default=stage.GetDefaultPrim()
    if not default:raise ValueError("Source scene requires a default prim")
    objects,_=collision_geometry(scene)
    if not objects:raise ValueError("Source scene has no enabled collision geometry")
    triangles=np.concatenate([obj["triangles"] for obj in objects])
    output.mkdir(parents=True,exist_ok=False)
    wrapper=Usd.Stage.CreateNew(str(output/"scene.usda"))
    UsdGeom.SetStageUpAxis(wrapper,"Z");UsdGeom.SetStageMetersPerUnit(wrapper,1)
    generated_layout = str(default.GetPath()) == "/World" and any(
        child.GetName().startswith("Floor_") for child in default.GetChildren())
    if generated_layout:
        # Keep native floor and object paths usable by the original samplers.
        wrapper.GetRootLayer().subLayerPaths = [os.path.relpath(scene, output)]
        wrapper.SetDefaultPrim(wrapper.GetPrimAtPath("/World"))
    else:
        world = UsdGeom.Xform.Define(wrapper, "/World")
        wrapper.SetDefaultPrim(world.GetPrim())
        source = UsdGeom.Xform.Define(wrapper, "/World/Scene")
        source.GetPrim().GetReferences().AddReference(os.path.relpath(scene, output), default.GetPath())
    mesh=UsdGeom.Mesh.Define(wrapper,"/World/RaycastMesh")
    mesh.CreatePointsAttr(triangles.reshape(-1,3).astype(np.float32))
    mesh.CreateFaceVertexCountsAttr([3]*len(triangles))
    mesh.CreateFaceVertexIndicesAttr(np.arange(3*len(triangles),dtype=np.int32))
    mesh.CreateSubdivisionSchemeAttr("none");mesh.CreateVisibilityAttr("invisible")
    wrapper.GetRootLayer().Save()
    write(output/"preparation.json",{"source_usd":str(scene),"source_sha256":file_hash(scene),
          "enabled_colliders":len(objects),"raycast_triangles":len(triangles),
          "source_scene_modified":False,"robot_traversal_verified":False})
    return output/"scene.usda"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd",required=True);parser.add_argument("--output",required=True)
    args=parser.parse_args();print(prepare(args.usd,args.output))
