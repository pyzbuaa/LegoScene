"""First-person observations of saved navigation states in the original USD scene."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from ..assets.artvip import file_hash
from ..scene.common import save_json
from .config import NavigationConfig
from .action_planner import ActionPlannerConfig
from .sampling import load_sampling_inputs


CAMERA_PATH = "/LegoSceneObservationCamera"


def camera_pose(state, config):
    """Return world position/forward/up; mount rotation is Rz(yaw) Ry(pitch) Rx(roll)."""
    x, y, z, yaw = state
    roll, pitch, heading = np.radians(config.rotation_rpy_deg)

    def rz(angle):
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    body = rz(yaw)
    mount = body @ rz(heading) @ ry @ rx
    return np.array([x, y, z]) + body @ config.offset_m, mount[:, 0], mount[:, 2]


def validate_episode(episode, metadata, planner):
    states = np.asarray(episode["reference_states"], dtype=float)
    actions = episode["actions"]
    if (states.ndim != 2 or states.shape[1] != 4 or not np.isfinite(states).all()
            or len(states) != len(actions) + 1 or not actions or actions[-1] != 0
            or any(type(action) is not int or action not in (0, 1, 2, 3) for action in actions)
            or 0 in actions[:-1]):
        raise ValueError("Invalid trajectory states/actions or STOP alignment")
    if (episode["floor_index"] != metadata["floor_index"]
            or episode["agent_config_sha256"] != metadata["config_sha256"]
            or not np.allclose(states[:, 2], metadata["elevation_m"], rtol=0, atol=1e-8)):
        raise ValueError("Episode floor or agent differs from navigation metadata")
    expected = states[:-1].copy()
    for index, action in enumerate(actions):
        if action == 1:
            expected[index, :2] += planner.forward_step_m * np.array([math.cos(states[index, 3]), math.sin(states[index, 3])])
        elif action in (2, 3):
            expected[index, 3] += math.radians(planner.turn_angle_deg) * (1 if action == 2 else -1)
    yaw_errors = (states[1:, 3] - expected[:, 3] + math.pi) % (2 * math.pi) - math.pi
    if not np.allclose(states[1:, :3], expected[:, :3], rtol=0, atol=1e-8) or np.max(np.abs(yaw_errors)) > 1e-8:
        raise ValueError("Trajectory motion does not match its action labels")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", episode["episode_id"]):
        raise ValueError("Unsafe episode ID")
    return states


def load_observation_inputs(tasks_directory, config, episode_ids=None):
    tasks = Path(tasks_directory).resolve()
    report_path, episodes_path = tasks / "sampling_report.json", tasks / "episodes.jsonl"
    report = json.loads(report_path.read_text())
    if report.get("schema_version") != "legoscene.navigation_tasks.v2":
        raise ValueError("Observations require navigation_tasks.v2")
    navigation = load_sampling_inputs(report["navigation_directory"])
    metadata = navigation["metadata"]
    agent = NavigationConfig.model_validate(report["agent_config"])
    if agent.identity() != metadata["config_sha256"] or config.agent_id != agent.agent.id:
        raise ValueError("Observation agent does not match the sampled agent")
    for path, checksum in navigation["input_sha256"].items():
        if report["input_sha256"].get(path) != checksum:
            raise ValueError(f"Navigation input changed after task sampling: {path}")
    for path, checksum in report["input_sha256"].items():
        if file_hash(Path(path)) != checksum:
            raise ValueError(f"Input changed after task sampling: {path}")
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]
    ids = {episode["episode_id"] for episode in episodes}
    if len(ids) != len(episodes) or len(episodes) != report["accepted_episodes"]:
        raise ValueError("Episode IDs or count differ from the sampling report")
    if episode_ids:
        if set(episode_ids) - ids:
            raise ValueError("Unknown requested episode ID")
        episodes = [episode for episode in episodes if episode["episode_id"] in episode_ids]
    if not episodes:
        raise ValueError("No episodes to render")
    planner = ActionPlannerConfig.model_validate(report["config"]["planner"])
    for episode in episodes:
        validate_episode(episode, metadata, planner)
    hashes = {**report["input_sha256"], str(report_path): file_hash(report_path), str(episodes_path): file_hash(episodes_path)}
    return {"metadata": metadata, "episodes": episodes, "input_sha256": hashes}


def normalize_depth(data, config):
    width, height = config.resolution
    depth = np.asarray(data, dtype=np.float32)
    if depth.shape == (height, width, 1):
        depth = depth[:, :, 0]
    if depth.shape != (height, width):
        raise ValueError("Unexpected depth buffer shape")
    near, far = config.clipping_range_m
    return np.where(np.isfinite(depth) & (depth >= near) & (depth <= far), depth, 0).astype(np.float32)


def goal_visibility(segmentation, target_path, resolution, min_pixels):
    data = np.asarray(segmentation["data"])
    width, height = resolution
    labels = segmentation["info"].get("idToLabels")
    if data.shape != (height, width) or data.dtype.kind not in "ui" or not isinstance(labels, dict):
        raise ValueError("Invalid instance ID segmentation data or path mapping")
    matches = [int(key) for key, path in labels.items()
               if isinstance(path, str) and (path == target_path or path.startswith(target_path + "/"))]
    mask = np.isin(data, matches)
    count = int(mask.sum())
    result = {"checked": True, "target_visible": count >= min_pixels, "visible_pixels": count,
              "image_fraction": count / (width * height), "min_visible_pixels": min_pixels,
              "target_prim_path": target_path, "method": "rendered instance ID pixels", "matched_instance_ids": matches}
    return result, mask


def _capture_buffers(annotators, step):
    # Cold RTX pipeline compilation can outlast a fixed number of app updates.
    deadline = time.monotonic() + 600
    while True:
        step(delta_time=0, rt_subframes=8, pause_timeline=True)
        buffers = {name: annotator.get_data(device="cpu") for name, annotator in annotators.items()}
        if (getattr(buffers["rgb"], "size", 0) and getattr(buffers["distance_to_image_plane"], "size", 0)
                and getattr(buffers["instance_id_segmentation"].get("data"), "size", 0)):
            return buffers
        if time.monotonic() >= deadline:
            return buffers
        time.sleep(.1)


@contextmanager
def observation_renderer(app, stage, config):
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom

    try:
        from isaacsim.core.rendering_manager import RenderingManager
    except ImportError:
        render_frame = app.update
    else:
        render_frame = RenderingManager.render
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Observation scene must use meters and Z up")
    if stage.GetPrimAtPath(CAMERA_PATH):
        raise ValueError("Reserved observation camera path already exists")
    edit_target = stage.GetEditTarget()
    stage.SetEditTarget(stage.GetSessionLayer())
    camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    transform = camera.AddTransformOp()
    width, height = config.resolution
    aperture = 20.
    camera.CreateProjectionAttr("perspective")
    camera.CreateHorizontalApertureAttr(aperture)
    camera.CreateVerticalApertureAttr(aperture * height / width)
    camera.CreateFocalLengthAttr(aperture / (2 * math.tan(math.radians(config.horizontal_fov_deg) / 2)))
    camera.CreateClippingRangeAttr(Gf.Vec2f(*config.clipping_range_m))
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(CAMERA_PATH, (width, height))
    annotators = {name: rep.annotators.get(name) for name in ("rgb", "distance_to_image_plane", "instance_id_segmentation")}
    try:
        for annotator in annotators.values():
            annotator.attach(product)
        for _ in range(40):
            render_frame()

        def capture(state):
            position, forward, up = camera_pose(state, config)
            view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*(position + forward)), Gf.Vec3d(*up))
            world = view.GetInverse()
            transform.Set(world)
            render_frame()
            buffers = _capture_buffers(annotators, rep.orchestrator.step)
            rgb = np.asarray(buffers["rgb"])
            if rgb.shape not in ((height, width, 3), (height, width, 4)) or rgb.dtype != np.uint8:
                raise ValueError(f"Isaac Sim returned an invalid RGB buffer: shape={rgb.shape}, "
                                 f"dtype={rgb.dtype}, payload={type(buffers['rgb']).__name__}")
            depth = normalize_depth(buffers["distance_to_image_plane"], config)
            quaternion = world.ExtractRotationQuat()
            pose = {"position_m": position.tolist(), "orientation_xyzw": [*quaternion.GetImaginary(), quaternion.GetReal()],
                    "forward_world": forward.tolist(), "up_world": up.tolist()}
            return {"rgb": rgb[:, :, :3].copy(), "depth": depth,
                    "segmentation": buffers["instance_id_segmentation"], "camera_pose": pose}

        yield capture
    finally:
        for annotator in annotators.values():
            annotator.detach()
        product.destroy()
        stage.RemovePrim(CAMERA_PATH)
        stage.SetEditTarget(edit_target)


def render_observations(app, inputs, config, output_directory):
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Sdf

    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=False)
    context = omni.usd.get_context()
    if not context.open_stage(inputs["metadata"]["scene_usd"]):
        raise ValueError("Isaac Sim could not open the original navigation scene")
    omni.timeline.get_timeline_interface().stop()
    stage = context.get_stage()
    for episode in inputs["episodes"]:
        target = Sdf.Path(episode["target_prim_path"])
        if not target.IsAbsolutePath() or not target.IsPrimPath() or not stage.GetPrimAtPath(target):
            raise ValueError("Episode target is missing from the original scene")
    outcomes = []
    with observation_renderer(app, stage, config.camera) as capture:
        for episode in inputs["episodes"]:
            folder = output / "episodes" / episode["episode_id"]
            (folder / "rgb").mkdir(parents=True)
            (folder / "depth").mkdir()
            frames = []
            for index, state in enumerate(episode["reference_states"]):
                frame = capture(state)
                rgb_path, depth_path = f"rgb/{index:06d}.png", f"depth/{index:06d}.npy"
                Image.fromarray(frame["rgb"]).save(folder / rgb_path)
                np.save(folder / depth_path, frame["depth"], allow_pickle=False)
                frames.append({"state_index": index, "body_state": state, "camera_pose": frame["camera_pose"],
                               "rgb": rgb_path, "depth": depth_path,
                               "valid_depth_pixels": int(np.count_nonzero(frame["depth"])),
                               "action_to_next": episode["actions"][index] if index < len(episode["actions"]) else None})
                if index % 20 == 0:
                    print(f"[Observations] {episode['episode_id']}: {index + 1}/{len(episode['reference_states'])} frames", flush=True)
            visibility, mask = goal_visibility(frame["segmentation"], episode["target_prim_path"],
                                               config.camera.resolution, config.goal_min_visible_pixels)
            Image.fromarray(mask.astype(np.uint8) * 255).save(folder / "goal_mask.png")
            with (folder / "frames.jsonl").open("w", encoding="utf-8") as stream:
                for item in frames:
                    stream.write(json.dumps(item, allow_nan=False) + "\n")
            outcome = {"episode_id": episode["episode_id"], "frame_count": len(frames),
                       "frames": str((folder / "frames.jsonl").relative_to(output)), "goal_visibility": visibility,
                       "goal_mask": str((folder / "goal_mask.png").relative_to(output))}
            outcomes.append(outcome)
            save_json(folder / "episode.json", outcome)
            print(f"[Observations] {episode['episode_id']}: goal visible={visibility['target_visible']}, pixels={visibility['visible_pixels']}", flush=True)
    for path, checksum in inputs["input_sha256"].items():
        if file_hash(Path(path)) != checksum:
            raise ValueError(f"Observation input changed during rendering: {path}")
    width, height = config.camera.resolution
    focal_px = width / (2 * math.tan(math.radians(config.camera.horizontal_fov_deg) / 2))
    report = {"schema_version": "legoscene.navigation_observations.v1", "status": "complete",
              "config": config.model_dump(), "config_sha256": config.identity(), "input_sha256": inputs["input_sha256"],
              "source_usd": inputs["metadata"]["scene_usd"], "source_agent_config_sha256": inputs["metadata"]["config_sha256"],
              "renderer": "Isaac Sim RayTracedLighting", "camera_axes": "USD: +X right, +Y up, -Z forward",
              "body_axes": "+X forward, +Y left, +Z up; origin at ground reference point",
              "mount_rotation": "Rz(yaw) Ry(pitch) Rx(roll), right-handed degrees",
              "intrinsics": {"fx": focal_px, "fy": focal_px, "cx": width / 2, "cy": height / 2,
                             "pixel_convention": "continuous raster coordinates; pixel centers at i+0.5,j+0.5"},
              "depth": {"type": "distance_to_image_plane", "unit": "meter", "dtype": "float32",
                        "invalid_value": 0, "invalid_definition": "nonfinite or outside configured near/far range"},
              "state_alignment": "frame[t] is state[t]; action_to_next moves to state[t+1]; final frame has null action",
              "timing": "discrete state observations; no physical action durations assigned",
              "proxy_playback_only": True, "robot_traversal_verified": False,
              "episode_count": len(outcomes), "frame_count": sum(item["frame_count"] for item in outcomes), "episodes": outcomes}
    save_json(output / "metadata.json", report)
    return report
