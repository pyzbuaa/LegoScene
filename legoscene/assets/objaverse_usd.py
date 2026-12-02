"""Convert processed THOR meshes to static, meter-scale Z-up USD assets."""

from __future__ import annotations

import gzip
import json
import pickle
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


SERIALIZED_SUFFIXES = (".pkl.gz", ".json.gz", ".json")
CONVERSION_VERSION = 2


def load_thor_asset(path):
    path = Path(path)
    if path.name.endswith(".pkl.gz"):
        # Only load trusted, locally installed Objaverse-THOR pickle assets.
        with gzip.open(path, "rb") as stream:
            return pickle.load(stream)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def thor_transform(y_rotation):
    """Match THOR's yRotOffset, then map Unity (x,y,z) to USD (x,z,y).

    Face winding is checked against transformed normals separately: processed
    archives contain both windings, sometimes within the same mesh.
    """
    angle = np.radians(float(y_rotation))
    c, s = np.cos(angle), np.sin(angle)
    result = np.array([[c, 0, s], [-s, 0, c], [0, 1, 0]])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite yRotOffset")
    return result


def vectors(values, axes, transform=None):
    result = np.array([[float(point[axis]) for axis in axes] for point in values])
    if result.ndim != 2 or result.shape[1] != len(axes) or not np.isfinite(result).all():
        raise ValueError("Invalid THOR vertex attributes")
    return result if transform is None else result @ transform.T


def write_mesh(stage, path, data, transform):
    from pxr import UsdGeom

    points = vectors(data["vertices"], "xyz", transform)
    indices = np.asarray(data["triangles"])
    if (indices.ndim != 1 or len(indices) == 0 or len(indices) % 3
            or not np.issubdtype(indices.dtype, np.integer)
            or indices.min() < 0 or indices.max() >= len(points)):
        raise ValueError("Invalid THOR triangle indices")
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
    mesh.CreateFaceVertexIndicesAttr(indices.tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateOrientationAttr("rightHanded")
    mesh.CreateExtentAttr([points.min(axis=0).tolist(), points.max(axis=0).tolist()])
    return mesh


def orient_mesh(mesh):
    points = np.asarray(mesh.GetPointsAttr().Get())
    normals = mesh.GetNormalsAttr().Get()
    if normals:
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3).copy()
        faces = points[indices]
        geometric = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        reverse = (geometric * np.asarray(normals)[indices].mean(axis=1)).sum(axis=1) < 0
        indices[reverse] = indices[reverse, ::-1]
        mesh.GetFaceVertexIndicesAttr().Set(indices.ravel().tolist())
    mesh.CreateDoubleSidedAttr(True)


def repair_converted_asset(path):
    """Upgrade this run's old conversion without changing source archives or UVs."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    if root.GetCustomDataByKey("legoscene:conversion_version") == CONVERSION_VERSION:
        return False
    orient_mesh(UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/Visual")))
    root.SetCustomDataByKey("legoscene:conversion_version", CONVERSION_VERSION)
    stage.GetRootLayer().Save()
    return True


def write_material(stage, mesh, data, source_dir, folder):
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    from PIL import Image, ImageOps

    material = UsdShade.Material.Define(stage, "/Asset/Material")
    shader = UsdShade.Shader.Define(stage, "/Asset/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.5))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if not data.get("uvs"):
        if any(data.get(key) for key in data if key.endswith("TexturePath")):
            raise ValueError("Textured THOR mesh has no UVs")
        return
    uv = vectors(data["uvs"], "xy")
    if len(uv) != len(data["vertices"]):
        raise ValueError("THOR UV count must match vertex count")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    ).Set(uv.tolist())
    reader = UsdShade.Shader.Define(stage, "/Asset/Material/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    def texture(name, filename, color_space):
        tex = UsdShade.Shader.Define(stage, "/Asset/Material/" + name)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("textures/" + filename))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        return tex

    for key, channel, space in (
        ("albedoTexturePath", "diffuseColor", "sRGB"),
        ("normalTexturePath", "normal", "raw"),
        ("emissionTexturePath", "emissiveColor", "sRGB"),
        ("metallicSmoothnessTexturePath", "metallic", "raw"),
    ):
        if not data.get(key):
            continue
        # Processed archives contain stale absolute paths; textures live beside the mesh.
        source = (source_dir / Path(data[key]).name).resolve()
        if not source.is_relative_to(source_dir.resolve()) or not source.is_file():
            raise FileNotFoundError(f"Missing THOR texture: {source}")
        target = folder / "textures" / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        tex = texture(channel, target.name, space)
        if channel == "metallic":
            shader.GetInput(channel).ConnectToSource(tex.ConnectableAPI(), "r")
            with Image.open(source) as image:
                smoothness = image.getchannel("A" if "A" in image.getbands() else "B")
                ImageOps.invert(smoothness).save(target.parent / "roughness.png")
            roughness = texture("roughness", "roughness.png", "raw")
            shader.GetInput("roughness").ConnectToSource(roughness.ConnectableAPI(), "r")
        else:
            value_type = Sdf.ValueTypeNames.Normal3f if channel == "normal" else Sdf.ValueTypeNames.Color3f
            if channel == "normal":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            shader.CreateInput(channel, value_type).ConnectToSource(tex.ConnectableAPI(), "rgb")


def convert_thor_asset(source, output):
    """Create one asset folder; never reuse an existing conversion across runs."""
    from pxr import Usd, UsdGeom, UsdPhysics

    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Conversion output already exists: {output}")
    data = load_thor_asset(source)
    transform = thor_transform(data.get("yRotOffset", 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".convert-", dir=output.parent) as temporary:
        folder = Path(temporary)
        stage = Usd.Stage.CreateNew(str(folder / "model.usdc"))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, "Z")
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
        mesh = write_mesh(stage, "/Asset/Visual", data, transform)
        if data.get("normals"):
            normals = vectors(data["normals"], "xyz", transform)
            if len(normals) != len(data["vertices"]):
                raise ValueError("THOR normal count must match vertex count")
            mesh.CreateNormalsAttr(normals.tolist())
            mesh.SetNormalsInterpolation("vertex")
        orient_mesh(mesh)
        stage.GetDefaultPrim().SetCustomDataByKey("legoscene:conversion_version", CONVERSION_VERSION)
        write_material(stage, mesh, data, source.parent, folder)
        colliders = data.get("colliders") or []
        for index, collider in enumerate(colliders):
            collision_mesh = write_mesh(stage, f"/Asset/Colliders/Part_{index}", collider, transform)
            collision_mesh.CreatePurposeAttr("guide")
            collision_mesh.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(collision_mesh.GetPrim()).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(collision_mesh.GetPrim()).CreateApproximationAttr("convexHull")
        if not colliders:
            # Static triangle mesh retains openings; an overall convex hull would seal them.
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
        stage.GetRootLayer().Save()
        stage = None
        folder.rename(output)
    return output / "model.usdc"
