"""Compose navigation paths and animated, nonphysical body proxies over a source USD."""

import json
from pathlib import Path

import numpy as np

from ..assets.artvip import file_hash
from ..scene.common import save_json
from .config import NavigationConfig


ROOT = "/World/NavigationVisualization"
COLORS = ((.05, .6, 1), (1, .5, .05), (.7, .15, .9), (0, .8, .55), (1, .2, .45), (.85, .75, .05))


def visualize_tasks(tasks_directory, output_directory, *, episode_ids=None, frames_per_action=6, fps=24):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    tasks = Path(tasks_directory).resolve()
    output = Path(output_directory).resolve()
    if output.exists():
        raise ValueError("Output directory already exists")
    if frames_per_action < 1 or fps < 1:
        raise ValueError("frames_per_action and fps must be positive")
    report_path = tasks / "sampling_report.json"
    report = json.loads(report_path.read_text())
    if report["schema_version"] != "legoscene.navigation_tasks.v2":
        raise ValueError("Visualization requires navigation_tasks.v2 action trajectories")
    metadata_path = Path(report["navigation_directory"]) / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if report["input_sha256"].get(str(metadata_path)) != file_hash(metadata_path):
        raise ValueError("Navigation metadata changed after task sampling")
    source = Path(metadata["scene_usd"])
    for path, checksum in metadata["usd_layer_sha256"].items():
        if report["input_sha256"].get(path) != checksum or file_hash(Path(path)) != checksum:
            raise ValueError(f"Source USD changed after task sampling: {path}")
    agent = NavigationConfig.model_validate(report["agent_config"])
    episodes = [json.loads(line) for line in (tasks / "episodes.jsonl").read_text().splitlines() if line.strip()]
    if len({episode["episode_id"] for episode in episodes}) != len(episodes):
        raise ValueError("Duplicate episode IDs")
    if episode_ids:
        unknown = set(episode_ids) - {episode["episode_id"] for episode in episodes}
        if unknown:
            raise ValueError("Unknown episode IDs: " + ", ".join(sorted(unknown)))
        episodes = [episode for episode in episodes if episode["episode_id"] in episode_ids]
    if not episodes:
        raise ValueError("No episodes to visualize")
    for episode in episodes:
        states = np.asarray(episode["reference_states"], dtype=float)
        actions = episode["actions"]
        if (states.ndim != 2 or states.shape[1] != 4 or not np.isfinite(states).all()
                or len(states) != len(actions) + 1 or not actions or actions[-1] != 0
                or any(action not in (0, 1, 2, 3) for action in actions)
                or not np.allclose(states[-1], states[-2], rtol=0, atol=1e-9)):
            raise ValueError("Invalid action/state alignment or nonfinite trajectory")
        if episode["floor_index"] != metadata["floor_index"] or episode["agent_config_sha256"] != agent.identity():
            raise ValueError("Episode floor or agent differs from navigation metadata")
    stage = Usd.Stage.Open(str(source))
    if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Source USD must use meters and Z up")
    if stage.GetPrimAtPath(ROOT):
        raise ValueError("Source USD already contains NavigationVisualization")
    floor_path = f"/World/Floor_{metadata['floor_index']}"
    if not stage.GetPrimAtPath(floor_path):
        raise ValueError("Selected floor is missing in source USD")
    output.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(output / "trajectories.usda"))
    stage.GetRootLayer().subLayerPaths = [str(source)]
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(max(len(episode["actions"]) for episode in episodes) * frames_per_action)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    hidden = []
    # Exported floor containers are untyped; visibility does not inherit through them.
    for prim in stage.GetPrimAtPath("/World").GetChildren():
        if prim.GetName().startswith("Floor_") and str(prim.GetPath()) != floor_path:
            hidden.append(str(prim.GetPath()))
            prim.SetActive(False)
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        ceiling = path.startswith(floor_path + "/Structure/") and prim.GetName() == "Ceiling"
        top_slab = path.startswith(floor_path + "/Structure/SlabEdges/Top_")
        if ceiling or top_slab or path == floor_path + "/Lighting/Ceiling":
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(path)
    UsdGeom.Xform.Define(stage, ROOT)

    def material(name, color):
        mat = UsdShade.Material.Define(stage, ROOT + "/Materials/" + name)
        shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color) * .5)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def cylinder(path, a, b, radius, mat):
        a, b = Gf.Vec3d(*map(float, a)), Gf.Vec3d(*map(float, b))
        shape = UsdGeom.Cylinder.Define(stage, path)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr((b - a).GetLength())
        shape.AddTranslateOp().Set((a + b) * .5)
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), (b - a).GetNormalized()).GetQuat()
        shape.AddOrientOp().Set(Gf.Quatf(rotation))
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
        return shape

    start_mat, goal_mat = material("Start", (0, 1, .1)), material("Goal", (1, .05, .05))
    heading_mat = material("Heading", (1, 1, 1))
    proxy = agent.agent.collision_proxy
    legend = []
    for index, episode in enumerate(episodes):
        path = ROOT + f"/Episode_{index + 1:03d}"
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        prim.SetCustomDataByKey("episode_id", episode["episode_id"])
        prim.SetCustomDataByKey("target_prim_path", episode["target_prim_path"])
        color = COLORS[index % len(COLORS)]
        mat = material(f"Route_{index + 1:03d}", color)
        states = np.asarray(episode["reference_states"], dtype=float)
        positions = states[:, :3]
        # Repeated positions represent turns and STOP; keep them in the animation.
        segment = 0
        for a, b in zip(positions, positions[1:]):
            if np.linalg.norm(b - a) > 1e-9:
                cylinder(path + f"/Route/Segment_{segment:04d}", a + [0, 0, .045], b + [0, 0, .045], .025, mat)
                segment += 1
        for name, point, endpoint_mat in (("Start", positions[0], start_mat), ("Goal", positions[-1], goal_mat)):
            cylinder(path + "/" + name, point + [0, 0, .008], point + [0, 0, .024], proxy.radius_m + .07, endpoint_mat)
        body = UsdGeom.Xform.Define(stage, path + "/Agent")
        translate = body.AddTranslateOp()
        rotate = body.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
        angles = np.degrees(np.unwrap(states[:, 3]))
        translate.Set(Gf.Vec3d(*positions[0]))
        rotate.Set(float(angles[0]))
        for frame, (position, angle) in enumerate(zip(positions, angles)):
            translate.Set(Gf.Vec3d(*position), frame * frames_per_action)
            rotate.Set(float(angle), frame * frames_per_action)
        cylinder(path + "/Agent/Body", (0, 0, .001), (0, 0, proxy.height_m + .001), proxy.radius_m, mat)
        tip = np.array([proxy.radius_m * .85, 0, proxy.height_m + .02])
        cylinder(path + "/Agent/Heading", (0, 0, tip[2]), tip, .014, heading_mat)
        for sign in (-1, 1):
            cylinder(path + f"/Agent/Arrow_{sign + 1}", tip + [-.06, sign * .045, 0], tip, .014, heading_mat)
        legend.append({"prim_path": path, "episode_id": episode["episode_id"], "color_rgb": color,
                       "target_prim_path": episode["target_prim_path"], "actions": len(episode["actions"]),
                       "end_frame": len(episode["actions"]) * frames_per_action})
    origin = np.asarray(metadata["origin_xy_m"])
    span = np.asarray(metadata["shape"])[::-1] * metadata["resolution_m"]
    center = Gf.Vec3d(*(origin + span / 2), metadata["elevation_m"])
    camera = UsdGeom.Camera.Define(stage, ROOT + "/Cameras/Overview")
    view = Gf.Matrix4d().SetLookAt(center + Gf.Vec3d(0, 0, float(max(span) * 1.5)), center, Gf.Vec3d(0, 1, 0))
    camera.AddTransformOp().Set(view.GetInverse())
    camera.CreateProjectionAttr("orthographic")
    camera.CreateHorizontalApertureAttr(float(max(span[0], span[1] * 4 / 3) * 11))
    camera.CreateVerticalApertureAttr(float(max(span[1], span[0] * 3 / 4) * 11))
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, float(max(span) * 4)))
    stage.GetRootLayer().Save()
    receipt = {"schema_version": "legoscene.navigation_visualization.v1", "source_usd": str(source),
               "source_layer_sha256": metadata["usd_layer_sha256"], "tasks_directory": str(tasks),
               "episodes_sha256": file_hash(tasks / "episodes.jsonl"), "hidden_prims": hidden,
               "camera": str(camera.GetPath()), "fps": fps, "frames_per_action": frames_per_action,
               "timing": "illustrative uniform action duration; not measured robot timing",
               "agent": agent.agent.model_dump(), "proxy_playback_only": True, "episodes": legend}
    save_json(output / "visualization.json", receipt)
    return receipt
