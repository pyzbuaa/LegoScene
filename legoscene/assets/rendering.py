"""Build static USD preview stages; capture them in the Isaac Sim process."""

import itertools
import math
from pathlib import Path

from .views import FRONT_BY_VIEW, VIEW_OFFSETS


def prepare_render_stage(record, root, output):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    geometry = record.geometry_metadata
    asset = UsdGeom.Xform.Define(stage, "/World/Asset")
    asset.AddTransformOp().Set(Gf.Matrix4d(*geometry.source_to_canonical).GetTranspose())
    source = stage.DefinePrim("/World/Asset/Source", "Xform")
    source.GetReferences().AddReference(str((Path(root) / record.usd_path).resolve()), geometry.source_prim_path)

    # Author overrides before Kit sees this stage; source files are never edited.
    shaders = set()
    materials = 0
    textures = set()
    pending = [source]
    while pending:
        prim = pending.pop()
        if prim.IsInstance():
            prim.SetInstanceable(False)
        pending.extend(prim.GetChildren())
        scripts = prim.GetAttribute("omni:scripting:scripts")
        if scripts:
            scripts.Set([])
        if prim.IsA(UsdGeom.Imageable):
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputePurpose() not in {"default", "render"}:
                imageable.MakeInvisible()
        if prim.IsA(UsdShade.Material):
            materials += 1
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        shaders.add(str(shader.GetIdAttr().Get() or shader.GetImplementationSourceAttr().Get()))
        for attr in prim.GetAttributes():
            if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            value = attr.Get()
            if not value or Path(value.path).suffix.lower() not in {".png", ".jpg", ".jpeg", ".exr", ".hdr", ".tif", ".tiff", ".bmp"}:
                continue
            stack = attr.GetPropertyStack()
            resolved = value.resolvedPath or Sdf.ComputeAssetPathRelativeToLayer(stack[0].layer, value.path)
            if not Path(resolved).is_file():
                raise ValueError(f"Missing source texture: {resolved}")
            textures.add(str(Path(resolved).resolve()))

    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    box = bounds.ComputeWorldBound(asset.GetPrim()).ComputeAlignedBox()
    low, high = tuple(box.GetMin()), tuple(box.GetMax())
    if any(abs(actual - expected) > 1e-4 for actual, expected in zip(
            low + high, geometry.bbox_min_m + geometry.bbox_max_m)):
        raise ValueError("Preview normalization differs from measured bounds")
    center = Gf.Vec3d(*[(a + b) / 2 for a, b in zip(low, high)])
    distance = math.sqrt(sum((b - a) ** 2 for a, b in zip(low, high))) * 2
    corners = [Gf.Vec3d(*point) for point in itertools.product(*zip(low, high))]
    views = []
    for view_id, direction in VIEW_OFFSETS.items():
        eye = center + Gf.Vec3d(*direction).GetNormalized() * distance
        view_matrix = Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 0, 1))
        camera = UsdGeom.Camera.Define(stage, f"/World/Cameras/{view_id}")
        camera.AddTransformOp().Set(view_matrix.GetInverse())
        camera.CreateProjectionAttr().Set("orthographic")
        projected = [view_matrix.Transform(point) for point in corners]
        span = max(max(p[axis] for p in projected) - min(p[axis] for p in projected) for axis in (0, 1)) * 1.16
        # USD camera aperture units are tenths of a world unit.
        camera.CreateHorizontalApertureAttr().Set(span * 10)
        camera.CreateVerticalApertureAttr().Set(span * 10)
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(.001, distance * 3))
        views.append({"id": view_id, "axis": FRONT_BY_VIEW.get(view_id),
                      "camera": str(camera.GetPath()), "position_m": list(eye)})

    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/Dome")
    dome.CreateIntensityAttr().Set(300)
    key = UsdLux.DistantLight.Define(stage, "/World/Lighting/Key")
    key.CreateIntensityAttr().Set(1000)
    key.AddRotateXYZOp().Set(Gf.Vec3f(-35, 20, 25))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(output))
    return {"appearance": "source_materials" if materials else "untextured_source",
            "material_count": materials, "shader_types": sorted(shaders),
            "textures": sorted(textures), "views": views}


def save_view_image(data, path, view_id):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    pixels = np.asarray(data)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or pixels.size == 0:
        raise ValueError(f"Renderer returned no RGB image for {view_id}")
    rgb = pixels[:, :, :3]
    if np.ptp(rgb) < 2:
        raise ValueError(f"Renderer returned a blank image for {view_id}")
    image = Image.fromarray(pixels).convert("RGBA")
    background = Image.new("RGBA", image.size, (225, 225, 225, 255))
    image = Image.alpha_composite(background, image).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 12, 155, 54), fill=(245, 245, 245))
    draw.text((22, 15), f"View {view_id}", fill=(25, 25, 25), font=ImageFont.load_default(size=28))
    image.save(path)
    return {"mean_rgb": float(rgb.mean()), "std_rgb": float(rgb.std()),
            "min_rgb": int(rgb.min()), "max_rgb": int(rgb.max())}


def save_contact_sheet(folder):
    from PIL import Image

    folder = Path(folder)
    sheet = Image.new("RGB", (1800, 1200), (225, 225, 225))
    for index, view_id in enumerate(VIEW_OFFSETS):
        with Image.open(folder / f"{view_id}.png") as image:
            sheet.paste(image.resize((600, 600)), ((index % 3) * 600, (index // 3) * 600))
    sheet.save(folder / "views.png")
