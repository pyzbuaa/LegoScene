"""Build real OpenUSD architecture and reference complete ArtVIP source graphs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from ..assets.artvip import file_hash
from ..procedural.models import ProceduralObject
from .common import save_json


def polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type not in {"MultiPolygon", "GeometryCollection"}:
        return []
    return [polygon for part in geometry.geoms for polygon in polygon_parts(part)]


def wall_sections(scene):
    """Join complete room boundaries, preserving each wall's own openings."""
    half = scene["wall_thickness"] / 2
    joined = unary_union([
        Polygon(room["vertices"], room.get("holes", [])).boundary.buffer(half, join_style=2)
        for room in scene["rooms"]
    ])
    profiles, openings = [], []
    levels = {0.0, scene["wall_height"]}
    for wall in scene["walls"]:
        line = LineString(wall["segment"])
        profiles.append(line.buffer(half, cap_style=2))
        holes = []
        for hole in wall["openings"]:
            start = hole["center_m"] - hole["width_m"] / 2
            end = hole["center_m"] + hole["width_m"] / 2
            bottom = hole.get("sill_m", 0)
            top = bottom + hole["height_m"]
            if start < -1e-6 or end > line.length + 1e-6 or bottom < 0 or top > scene["wall_height"] + 1e-6:
                raise ValueError(f"Opening outside wall: {wall['id']}")
            footprint = LineString([line.interpolate(start), line.interpolate(end)]).buffer(half, cap_style=2)
            holes.append((bottom, top, footprint))
            levels.update((bottom, top))
        openings.append(holes)
    flat = unary_union(profiles)
    for bottom, top in zip(sorted(levels), sorted(levels)[1:]):
        if top - bottom < 1e-7:
            continue
        z = (bottom + top) / 2
        active = [[p for low, high, p in holes if low < z < high] for holes in openings]
        apertures = unary_union([p for holes in active for p in holes])
        # A doorway in one wall must not remove the perpendicular wall at its endpoint.
        solids = unary_union([profile.difference(unary_union(holes)) for profile, holes in zip(profiles, active)])
        expected = joined.difference(apertures).union(solids)
        yield bottom, top, expected, expected.difference(flat)


def slab_edge_bands(scenes, settings):
    """Cover the full wall thickness at foundations, floor interfaces and roof edges."""
    for index, scene in enumerate(scenes):
        boundary = Polygon(scene["boundary"]["polygon"])
        elevation = scene["elevation_m"]
        top = elevation + scene["wall_height"]
        if index + 1 < len(scenes):
            upper = scenes[index + 1]
            if (not boundary.equals(Polygon(upper["boundary"]["polygon"])) or not math.isclose(
                    elevation + scene["floor_height_m"], upper["elevation_m"], abs_tol=1e-6)):
                raise ValueError("Floor boundaries and elevations must form an aligned floor stack")
            end = upper["elevation_m"]
        else:
            end = top + settings.ceiling_thickness_m
        if end <= top:
            raise ValueError("Floor interface must be above the clear wall height")
        footprint = boundary.boundary.buffer(scene["wall_thickness"] / 2, join_style=2)
        if index == 0:
            yield index, "Base", footprint, elevation - settings.floor_thickness_m, elevation
        yield index, "Top", footprint, top, end


def extruded_mesh(stage, path, polygon, bottom, top, material, *, collision=True):
    from pxr import UsdGeom, UsdPhysics

    polygon = orient(polygon, sign=1.0)
    triangles = list(constrained_delaunay_triangles(polygon).geoms)
    if abs(sum(triangle.area for triangle in triangles) - polygon.area) > 1e-6:
        raise ValueError(f"Incomplete slab triangulation: {path}")
    points, faces = [], []

    def triangle(vertices):
        start = len(points)
        points.extend(vertices)
        faces.extend((start, start + 1, start + 2))

    for part in triangles:
        xy = list(part.exterior.coords)[:3]
        if not part.exterior.is_ccw:
            xy.reverse()
        triangle([(x, y, top) for x, y in xy])
        triangle([(x, y, bottom) for x, y in reversed(xy)])
    for ring in [polygon.exterior, *polygon.interiors]:
        for (ax, ay), (bx, by) in zip(ring.coords, list(ring.coords)[1:]):
            triangle([(ax, ay, bottom), (bx, by, bottom), (bx, by, top)])
            triangle([(ax, ay, bottom), (bx, by, top), (ax, ay, top)])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(points)
    mesh.GetFaceVertexCountsAttr().Set([3] * (len(faces) // 3))
    mesh.GetFaceVertexIndicesAttr().Set(faces)
    mesh.GetSubdivisionSchemeAttr().Set("none")
    mesh.GetDoubleSidedAttr().Set(True)
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    bind_material(mesh.GetPrim(), material)
    return mesh


def bind_material(prim, material):
    from pxr import UsdShade

    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def material(stage, path, color, roughness=0.6, opacity=1.0):
    from pxr import Gf, Sdf, UsdShade

    result = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    result.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return result


def cube(
    stage, path, center, dimensions, appearance, yaw=0, collision=True, opposite_material=None
):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    if opposite_material is None:
        shape = UsdGeom.Cube.Define(stage, path)
        shape.GetSizeAttr().Set(1.0)
    else:
        shape = UsdGeom.Mesh.Define(stage, path)
        shape.GetPointsAttr().Set(
            [
                (-0.5, -0.5, -0.5),
                (0.5, -0.5, -0.5),
                (0.5, 0.5, -0.5),
                (-0.5, 0.5, -0.5),
                (-0.5, -0.5, 0.5),
                (0.5, -0.5, 0.5),
                (0.5, 0.5, 0.5),
                (-0.5, 0.5, 0.5),
            ]
        )
        shape.GetFaceVertexCountsAttr().Set([4] * 6)
        shape.GetFaceVertexIndicesAttr().Set(
            [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
        )
        shape.GetSubdivisionSchemeAttr().Set("none")
    shape.AddTranslateOp().Set(Gf.Vec3d(*center))
    if yaw:
        shape.AddRotateZOp().Set(float(yaw))
    shape.AddScaleOp().Set(Gf.Vec3f(*dimensions))
    if collision:
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    bind_material(shape.GetPrim(), appearance)
    if opposite_material is not None:
        subset = UsdGeom.Subset.CreateGeomSubset(
            shape, "OppositeFace", UsdGeom.Tokens.face, [2], "materialBind"
        )
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(opposite_material)
    return shape


def export_wall(
    stage, path, wall, height, thickness, elevation, appearance, opposite_material=None
):
    a, b = map(np.array, wall["segment"])
    tangent = (b - a) / wall["length_m"]
    yaw = math.degrees(math.atan2(tangent[1], tangent[0]))
    xs = {0.0, wall["length_m"]}
    zs = {0.0, height}
    for hole in wall["openings"]:
        xs.update((hole["center_m"] - hole["width_m"] / 2, hole["center_m"] + hole["width_m"] / 2))
        zs.update((hole.get("sill_m", 0), hole.get("sill_m", 0) + hole["height_m"]))
    index = 0
    for start, end in zip(sorted(xs), sorted(xs)[1:]):
        for bottom, top in zip(sorted(zs), sorted(zs)[1:]):
            x, z = (start + end) / 2, (bottom + top) / 2
            if top - bottom < 1e-7 or end - start < 1e-7:
                continue
            if any(
                abs(x - h["center_m"]) < h["width_m"] / 2
                and h.get("sill_m", 0) < z < h.get("sill_m", 0) + h["height_m"]
                for h in wall["openings"]
            ):
                continue
            point = a + tangent * x
            cube(
                stage,
                f"{path}/Part_{index}",
                (float(point[0]), float(point[1]), elevation + z),
                (end - start, thickness, top - bottom),
                appearance,
                yaw,
                opposite_material=opposite_material,
            )
            index += 1


def rebase_fixed_joints(stage, root):
    """Adapted from RoboHome: world-fixed bases follow the placed native asset."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    count = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        for relation in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            for target in relation.GetTargets():
                if not target.HasPrefix(root.GetPath()) or not stage.GetPrimAtPath(target):
                    raise ValueError(f"Broken or escaped joint target: {target}")
        if prim.IsA(UsdPhysics.FixedJoint) and not joint.GetBody0Rel().GetTargets():
            targets = joint.GetBody1Rel().GetTargets()
            if len(targets) != 1:
                raise ValueError("World-fixed joint has no unique body")
            local = Gf.Matrix4d(1.0)
            local.SetRotate(Gf.Quatd(joint.GetLocalRot1Attr().Get()))
            local.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
            anchor = local * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(targets[0]))
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(anchor.ExtractTranslation()))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(anchor.ExtractRotationQuat().GetNormalized()))
            count += 1
    return count


def export_room_lights(stage, prefix, scene, settings):
    from pxr import Gf, UsdGeom, UsdLux

    UsdGeom.Xform.Define(stage, prefix + "/Lighting/Ceiling")
    margin = scene["wall_thickness"] / 2 + .05
    for room_index, room in enumerate(scene["rooms"]):
        polygon = Polygon(room["vertices"], room.get("holes", []))
        safe = polygon.buffer(-margin, join_style=2)
        if safe.is_empty:
            raise ValueError(f"Room has no clear space for ceiling lights: {room['id']}")
        x0, y0, x1, y1 = polygon.bounds
        columns = max(1, math.ceil((x1 - x0) / settings.spacing_m))
        rows = max(1, math.ceil((y1 - y0) / settings.spacing_m))
        index = 0
        for column in range(columns):
            for row in range(rows):
                cell = box(x0 + (x1 - x0) * column / columns, y0 + (y1 - y0) * row / rows,
                           x0 + (x1 - x0) * (column + 1) / columns, y0 + (y1 - y0) * (row + 1) / rows)
                for patch in polygon_parts(safe.intersection(cell)):
                    if patch.area < 1e-8:
                        continue
                    center = patch.centroid
                    if not patch.contains(center):
                        center = patch.representative_point()
                    size = min(1.2, (center.distance(polygon.boundary) - margin) * math.sqrt(2) * .95)
                    if size <= 0:
                        raise ValueError(f"Ceiling light does not fit room: {room['id']}")
                    light = UsdLux.RectLight.Define(stage, prefix + f"/Lighting/Ceiling/Room_{room_index}/Light_{index}")
                    light.AddTranslateOp().Set(Gf.Vec3d(center.x, center.y, scene["elevation_m"] + scene["wall_height"] - .12))
                    light.CreateWidthAttr().Set(size)
                    light.CreateHeightAttr().Set(size)
                    light.CreateIntensityAttr().Set(settings.intensity)
                    light.CreateNormalizeAttr().Set(False)
                    light.GetPrim().SetCustomDataByKey("legoscene:room_id", room["id"])
                    index += 1


def export_scene(scenes, catalog, settings, output, materials, *, lighting=None, layout_reports=None):
    from pxr import Gf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics
    from ..assets.config import LightingConfig

    lighting = lighting or LightingConfig()
    output = Path(output).resolve()
    edge_bands = list(slab_edge_bands(scenes, settings))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".building.usda")
    stage = Usd.Stage.CreateNew(str(temporary))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
    physics.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr().Set(9.81)
    wall_mat = floor_mat = None
    if materials is not None:
        wall_mat = material(
            stage, "/World/Materials/Wall", materials["wall"]["color"], materials["wall"]["roughness"]
        )
        floor_mat = material(
            stage,
            "/World/Materials/Floor",
            materials["floor"]["color"],
            materials["floor"]["roughness"],
        )
    materials = materials or {}
    door_mat = material(stage, "/World/Materials/Door", (0.35, 0.22, 0.12), 0.45)
    glass = material(stage, "/World/Materials/Glass", (0.7, 0.85, 0.95), 0.1, 0.2)
    frame = material(stage, "/World/Materials/Frame", (0.12, 0.13, 0.14), 0.35)
    procedural_materials = {}
    if any(scene.get("procedural_objects") for scene in scenes):
        for name, color, roughness in (("wood", (.55, .35, .18), .65),
                                       ("metal", (.18, .2, .22), .35), ("rubber", (.12, .12, .12), .85)):
            procedural_materials[name] = material(stage, "/World/Materials/Procedural_" + name, color, roughness)
    expected = []
    for floor_number, scene in enumerate(scenes, 1):
        prefix = f"/World/Floor_{floor_number}"
        elevation = scene["elevation_m"]
        room_materials = {}
        for room_index, room in enumerate(scene["rooms"]):
            path = prefix + f"/Structure/Room_{room_index}"
            polygon = Polygon(room["vertices"], room.get("holes", []))
            parameters = materials.get("room_materials", {}).get(f"{floor_number}/{room['id']}")
            if parameters is not None:
                room_floor = material(
                    stage,
                    f"/World/Materials/Floor_{floor_number}_{room_index}",
                    parameters["floor"]["color"],
                    parameters["floor"]["roughness"],
                )
                room_wall = material(
                    stage,
                    f"/World/Materials/Wall_{floor_number}_{room_index}",
                    parameters["wall"]["color"],
                    parameters["wall"]["roughness"],
                )
            else:
                room_floor, room_wall = floor_mat, wall_mat
            room_materials[room["id"]] = (room_floor, room_wall)
            if room.get("type", "").lower() not in {"stair", "elevator"}:
                extruded_mesh(
                    stage,
                    path + "/Floor",
                    polygon,
                    elevation - settings.floor_thickness_m,
                    elevation,
                    room_floor,
                )
                extruded_mesh(
                    stage,
                    path + "/Ceiling",
                    polygon,
                    elevation + scene["wall_height"],
                    elevation + scene["wall_height"] + settings.ceiling_thickness_m,
                    room_wall,
                )
            else:
                if floor_number == 1:
                    extruded_mesh(
                        stage,
                        path + "/CoreBase",
                        polygon,
                        elevation - settings.floor_thickness_m,
                        elevation,
                        floor_mat,
                    )
                if floor_number == len(scenes):
                    extruded_mesh(
                        stage,
                        path + "/CoreRoof",
                        polygon,
                        elevation + scene["wall_height"],
                        elevation + scene["wall_height"] + settings.ceiling_thickness_m,
                        wall_mat,
                    )
        for part in scene.get("stairs_geometry", []):
            cube(
                stage,
                prefix + "/Stairs/" + part["name"],
                part["center"],
                part["dimensions"],
                floor_mat,
                part["yaw_deg"],
            )
        for level, (bottom, top, _, junctions) in enumerate(wall_sections(scene)):
            for index, polygon in enumerate(polygon_parts(junctions)):
                extruded_mesh(
                    stage, prefix + f"/Structure/Junctions/Level_{level}_Part_{index}", polygon,
                    elevation + bottom, elevation + top, wall_mat,
                )
        for index, name, footprint, bottom, top in edge_bands:
            if index == floor_number - 1:
                for part, polygon in enumerate(polygon_parts(footprint)):
                    extruded_mesh(stage, prefix + f"/Structure/SlabEdges/{name}_{part}",
                                  polygon, bottom, top, wall_mat)
        for wall in scene["walls"]:
            a, b = map(np.array, wall["segment"])
            tangent = (b - a) / wall["length_m"]
            normal = np.array((-tangent[1], tangent[0]))
            owner = next(r for r in scene["rooms"] if r["id"] == wall["rooms"][0])
            polygon = Polygon(owner["vertices"], owner.get("holes", []))
            owner_on_positive = polygon.contains(Point((a + b) / 2 + normal * 0.05))
            owner_material = room_materials[owner["id"]][1]
            other_material = (
                room_materials[wall["rooms"][1]][1] if len(wall["rooms"]) == 2 else wall_mat
            )
            positive_material, negative_material = (
                (owner_material, other_material)
                if owner_on_positive
                else (other_material, owner_material)
            )
            export_wall(
                stage,
                prefix + "/Structure/" + wall["id"],
                wall,
                scene["wall_height"],
                scene["wall_thickness"],
                elevation,
                positive_material,
                negative_material,
            )
            if not owner_on_positive:
                normal = -normal
            for hole in wall["openings"]:
                if hole.get("connection_type") == "open" or not hole.get("render_frame", True):
                    continue
                center = np.array(hole["center_xy_m"])
                yaw = math.degrees(math.atan2(tangent[1], tangent[0]))
                path = prefix + "/Structure/" + hole["id"]
                if hole["kind"] == "windows":
                    cube(
                        stage,
                        path + "/Glass",
                        (*map(float, center), elevation + hole["sill_m"] + hole["height_m"] / 2),
                        (hole["width_m"], 0.012, hole["height_m"]),
                        glass,
                        yaw,
                    )
                elif hole["connection_type"] == "door":
                    hinge = center - tangent * (hole["width_m"] / 2 - 0.035)
                    leaf_center = hinge + normal * (hole["width_m"] - 0.07) / 2
                    leaf_yaw = math.degrees(math.atan2(normal[1], normal[0]))
                    leaf = cube(
                        stage,
                        path + "/Leaf",
                        (*map(float, leaf_center), elevation + hole["height_m"] / 2),
                        (hole["width_m"] - 0.07, 0.035, hole["height_m"] - 0.03),
                        door_mat,
                        leaf_yaw,
                    )
                    leaf.GetPrim().SetCustomDataByKey("legoscene:open", True)
                for side in (-1, 1):
                    thickness = hole.get("frame_thickness_m", .04)
                    side_height = hole["height_m"] - (thickness if "frame_thickness_m" in hole else 0)
                    point = center + tangent * side * (hole["width_m"] / 2 - thickness / 2)
                    bottom = hole.get("sill_m", 0)
                    cube(
                        stage,
                        path + f"/Jamb_{'L' if side < 0 else 'R'}",
                        (*map(float, point), elevation + bottom + side_height / 2),
                        (thickness, scene["wall_thickness"] + 0.015, side_height),
                        frame,
                        yaw,
                    )
                if "frame_thickness_m" in hole:
                    thickness = hole["frame_thickness_m"]
                    cube(
                        stage, path + "/Lintel",
                        (*map(float, center), elevation + hole["height_m"] - thickness / 2),
                        (hole["width_m"], scene["wall_thickness"] + .015, thickness), frame, yaw,
                    )
        used_names = set()
        for index, item in enumerate(
            scene["floor_objects"] + scene["wall_objects"] + scene["small_objects"]
        ):
            record = catalog.get(item["assetId"])
            source = catalog.resolve_usd(record.asset_id)
            if file_hash(source) != record.content_hash:
                raise ValueError(f"Asset changed before assembly: {source}")
            name = Tf.MakeValidIdentifier(item["roomId"] + "_" + item["object_name"])
            if name in used_names:
                raise ValueError("USD instance name collision")
            used_names.add(name)
            path = prefix + "/Objects/" + name
            instance = UsdGeom.Xform.Define(stage, path)
            instance.AddTranslateOp().Set(
                Gf.Vec3d(*item["center_xy_m"], elevation + item["base_z_m"])
            )
            instance.AddRotateZOp().Set(float(item["yaw_deg"]))
            normalization = UsdGeom.Xform.Define(stage, path + "/Normalization")
            geometry = record.geometry_metadata
            normalization.AddTransformOp().Set(
                Gf.Matrix4d(*geometry.source_to_canonical).GetTranspose()
            )
            reference = stage.DefinePrim(path + "/Normalization/Source", "Xform")
            source_path = (source.relative_to(output.parent).as_posix()
                           if source.is_relative_to(output.parent) else str(source))
            reference.GetReferences().AddReference(source_path, geometry.source_prim_path)
            instance.GetPrim().SetCustomDataByKey("legoscene:asset_id", record.asset_id)
            instance.GetPrim().SetCustomDataByKey("legoscene:room_id", item["roomId"])
            joints = [p for p in Usd.PrimRange(reference) if p.IsA(UsdPhysics.Joint)]
            if joints and abs(geometry.meters_per_unit - 1.0) > 1e-8:
                raise ValueError(
                    "Articulated units require a physical offline conversion, not only visual scaling"
                )
            rebase_fixed_joints(stage, reference)
            for panel_index, panel in enumerate(item.get("privacy_geometry", [])):
                cube(
                    stage,
                    prefix + f"/Structure/Privacy_{index}_{panel_index}",
                    (*panel["center_xy_m"], elevation + panel["dimensions_m"][2] / 2),
                    panel["dimensions_m"],
                    wall_mat,
                    panel["yaw_deg"],
                )
            expected.append(
                {
                    "path": path,
                    "dimensions_m": item["dimensions_m"],
                    "yaw_deg": item["yaw_deg"],
                    "base_z_m": elevation + item["base_z_m"],
                    "asset_id": record.asset_id,
                }
            )
        for data in scene.get("procedural_objects", []):
            item = ProceduralObject.model_validate(data)
            if item.position_m is None:
                raise ValueError(f"Procedural object has not been placed: {item.id}")
            path = prefix + "/Procedural/" + item.id
            root = UsdGeom.Xform.Define(stage, path)
            root.AddTranslateOp().Set(Gf.Vec3d(*item.position_m))
            root.AddRotateZOp().Set(item.yaw_deg)
            root.GetPrim().SetCustomDataByKey("legoscene:procedural_type", item.type)
            root.GetPrim().SetCustomDataByKey("legoscene:room_id", item.placement.room_id)
            for part in item.parts:
                cube(stage, path + "/" + part.name, part.center_m, part.dimensions_m,
                     procedural_materials[part.material])
        export_room_lights(stage, prefix, scene, lighting)
    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/Sky")
    dome.CreateIntensityAttr().Set(lighting.sky_intensity)
    stage.GetRootLayer().Save()
    report = validate_export(temporary, expected, scenes=scenes, settings=settings)
    if layout_reports is not None:
        report["layout_passed"] = all(item["passed"] for item in layout_reports)
        report["complete"] = all(item["complete"] for item in layout_reports)
        report["omitted_requests"] = [name for item in layout_reports for name in item["omitted_requests"]]
        report["errors"].extend(error for item in layout_reports for error in item["errors"])
        report["passed"] = report["passed"] and report["layout_passed"]
    save_json(output.with_suffix(".validation.json"), report)
    if not report["passed"]:
        raise ValueError(f"USD validation failed: {report['errors']}")
    stage = None
    temporary.replace(output)
    return str(output)


def validate_architecture(stage, scenes, settings):
    """Check the authored wall meshes at every opening-height interval and slab edge."""
    from pxr import Gf, Usd, UsdGeom

    errors = []
    solids = {}
    cache = UsdGeom.XformCache()
    for index, scene in enumerate(scenes):
        root = stage.GetPrimAtPath(f"/World/Floor_{index + 1}/Structure")
        names = {wall["id"] for wall in scene["walls"]} | {"Junctions", "SlabEdges"}
        solids[index] = []
        if not root:
            errors.append(f"missing_structure:floor_{index + 1}")
            continue
        for prim in Usd.PrimRange(root):
            relative = str(prim.GetPath()).removeprefix(str(root.GetPath()) + "/")
            if relative.split("/")[0] not in names:
                continue
            matrix = cache.GetLocalToWorldTransform(prim)
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = [matrix.Transform(Gf.Vec3d(p)) for p in mesh.GetPointsAttr().Get()]
                faces, start = [], 0
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                for count in mesh.GetFaceVertexCountsAttr().Get():
                    face = Polygon([(points[i][0], points[i][1]) for i in indices[start:start + count]])
                    if face.area > 1e-12:
                        faces.append(face)
                    start += count
                footprint = unary_union(faces)
            elif prim.IsA(UsdGeom.Cube):
                half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
                points = [matrix.Transform(Gf.Vec3d(x, y, z))
                          for x in (-half, half) for y in (-half, half) for z in (-half, half)]
                footprint = MultiPoint([(p[0], p[1]) for p in points]).convex_hull
            else:
                continue
            solids[index].append((min(p[2] for p in points), max(p[2] for p in points), footprint))

    targets = [(index, "wall", scene["elevation_m"] + (low + high) / 2, expected)
               for index, scene in enumerate(scenes) for low, high, expected, _ in wall_sections(scene)]
    targets.extend((index, "slab_edge", (low + high) / 2, footprint)
                   for index, _, footprint, low, high in slab_edge_bands(scenes, settings))
    for index, kind, z, expected in targets:
        actual = unary_union([p for low, high, p in solids[index] if low < z < high])
        missing = expected.difference(actual.buffer(1e-5)).area
        extra = actual.difference(expected.buffer(1e-5)).area
        if missing > 1e-8 or extra > 1e-8:
            errors.append(f"architecture_{kind}:floor_{index + 1}:z={z:.6f}:missing={missing:.8f}:extra={extra:.8f}")
    return {"passed": not errors, "errors": errors, "checked_sections": len(targets),
            "tolerance_m": 1e-5, "scope": "wall_junction_and_exterior_slab_edge_cross_sections_preserving_openings"}


def validate_procedural_export(stage, scenes):
    from pxr import Usd, UsdGeom, UsdPhysics

    errors = []
    objects = parts = 0
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for index, scene in enumerate(scenes):
        for data in scene.get("procedural_objects", []):
            item = ProceduralObject.model_validate(data)
            objects += 1
            path = f"/World/Floor_{index + 1}/Procedural/{item.id}"
            root = stage.GetPrimAtPath(path)
            if not root or item.position_m is None:
                errors.append("missing_procedural_instance:" + item.id)
                continue
            angle = math.radians(item.yaw_deg)
            cosine, sine = math.cos(angle), math.sin(angle)
            expected_colliders = {path + "/" + part.name for part in item.parts}
            actual_colliders = {str(prim.GetPath()) for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)}
            if actual_colliders != expected_colliders:
                errors.append("procedural_collider_mismatch:" + item.id)
            for part in item.parts:
                parts += 1
                prim = stage.GetPrimAtPath(path + "/" + part.name)
                if not prim or not prim.IsA(UsdGeom.Cube):
                    errors.append("missing_procedural_part:" + item.id + "/" + part.name)
                    continue
                if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    errors.append("disabled_procedural_collision:" + item.id + "/" + part.name)
                x, y, z = part.center_m
                center = (item.position_m[0] + x * cosine - y * sine,
                          item.position_m[1] + x * sine + y * cosine, item.position_m[2] + z)
                width, depth, height = part.dimensions_m
                half = ((abs(cosine) * width + abs(sine) * depth) / 2,
                        (abs(sine) * width + abs(cosine) * depth) / 2, height / 2)
                bounds = cache.ComputeWorldBound(prim).ComputeAlignedBox()
                if any(abs(actual - wanted) > 1e-4 for actual, wanted in zip(
                    (*bounds.GetMin(), *bounds.GetMax()),
                    (*[v - h for v, h in zip(center, half)], *[v + h for v, h in zip(center, half)]),
                )):
                    errors.append("procedural_transform_mismatch:" + item.id + "/" + part.name)
    return {"passed": not errors, "errors": errors, "object_count": objects, "part_count": parts,
            "robot_traversal_verified": False, "scope": "authored_box_parts_transforms_and_collision_shapes"}


def validate_stair_export(stage, scenes):
    """Verify authored stair transforms and collision shapes in world coordinates."""
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    errors, count = [], 0
    for scene in scenes:
        for part in scene.get("stairs_geometry", []):
            count += 1
            path = f"/World/Floor_{scene['floor_index']}/Stairs/{part['name']}"
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Cube):
                errors.append("missing_stair_part:"+path)
                continue
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                errors.append("disabled_stair_collision:"+path)
            angle = math.radians(part["yaw_deg"])
            width, depth, height = part["dimensions"]
            half = [(abs(math.cos(angle))*width+abs(math.sin(angle))*depth)/2,
                    (abs(math.sin(angle))*width+abs(math.cos(angle))*depth)/2, height/2]
            center = part["center"]
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if any(abs(actual-wanted) > 1e-5 for actual, wanted in zip(
                    (*bounds.GetMin(), *bounds.GetMax()),
                    (*[v-h for v,h in zip(center, half)], *[v+h for v,h in zip(center, half)]))):
                errors.append("stair_transform_mismatch:"+path)
    return {"passed": not errors, "errors": errors, "part_count": count,
            "scope": "authored_stair_parts_world_transforms_and_collision"}


def validate_export(path, expected, *, scenes=None, settings=None):
    from pxr import Usd, UsdGeom, UsdUtils

    stage = Usd.Stage.Open(str(path))
    errors = []
    if stage is None or not stage.GetDefaultPrim():
        return {"passed": False, "errors": ["USD is not loadable"]}
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    errors.extend("unresolved_dependency:" + str(value) for value in unresolved)
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
        useExtentsHint=False,
    )
    for item in expected:
        prim = stage.GetPrimAtPath(item["path"])
        if not prim:
            errors.append("missing_instance:" + item["path"])
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        yaw = item["yaw_deg"]
        wanted = item["dimensions_m"][:2] if yaw % 180 == 0 else item["dimensions_m"][1::-1]
        wanted = list(wanted) + [item["dimensions_m"][2]]
        if (
            any(abs(a - b) > 1e-4 for a, b in zip(bounds.GetSize(), wanted))
            or abs(bounds.GetMin()[2] - item["base_z_m"]) > 1e-4
        ):
            errors.append("instance_transform_mismatch:" + item["path"])
    architecture = validate_architecture(stage, scenes, settings) if scenes is not None else None
    if architecture is not None:
        errors.extend(architecture["errors"])
    procedural = validate_procedural_export(stage, scenes) if scenes is not None else None
    if procedural is not None:
        errors.extend(procedural["errors"])
    stairs = validate_stair_export(stage, scenes) if scenes is not None else None
    if stairs is not None:
        errors.extend(stairs["errors"])
    return {
        "passed": not errors,
        "errors": errors,
        "instance_count": len(expected),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "physics_simulation_verified": False,
        "architecture": architecture,
        "procedural": procedural,
        "stairs": stairs,
        "scope": "composition_dependencies_instance_transforms_architectural_cross_sections_and_procedural_parts",
    }
