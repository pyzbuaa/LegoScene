"""Export action trajectories as an animated USD; optionally render it with Isaac Sim."""

import argparse
import os
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / ".cache" / "isaac-python"))


def render_overview(app, output, camera):
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image

    if not omni.usd.get_context().open_stage(str(output / "trajectories.usda")):
        raise ValueError("Isaac Sim could not open trajectory visualization")
    omni.timeline.get_timeline_interface().stop()
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(camera, (1280, 960))
    annotator = rep.annotators.get("rgb")
    annotator.attach(product)
    try:
        for _ in range(40):
            app.update()
        for _ in range(3):
            rep.orchestrator.step(delta_time=0, rt_subframes=32, pause_timeline=True)
            pixels = annotator.get_data(device="cpu")
            if getattr(pixels, "size", 0):
                break
        if not getattr(pixels, "size", 0):
            raise ValueError("Isaac Sim returned no RGB pixels")
        Image.fromarray(pixels).save(output / "overview.png")
        print(f"[Visualization] Rendered {output / 'overview.png'}", flush=True)
    finally:
        annotator.detach()
        product.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="Directory containing v2 episodes.jsonl and sampling_report.json")
    parser.add_argument("--output", required=True, help="New directory for the composed USD")
    parser.add_argument("--episode-id", action="append", help="Only show this episode; may be repeated")
    parser.add_argument("--frames-per-action", type=int, default=6)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--render", action="store_true", help="Render overview.png; requires Isaac Sim python.sh")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists() or args.frames_per_action < 1 or args.fps < 1:
        parser.error("output must be a new directory; frames-per-action and fps must be positive")
    app = None
    if args.render:
        from isaacsim import SimulationApp

        # Initialize Kit before importing USD, using its bundled USD version.
        runtime = output.parent / (output.name + "-runtime")
        runtime.mkdir(parents=True, exist_ok=True)
        sys.argv = [sys.argv[0], "--portable-root", str(runtime)]
        app = SimulationApp({
            "headless": True, "renderer": "RayTracedLighting", "multi_gpu": False, "active_gpu": 0,
            "width": 1280, "height": 960, "create_new_stage": False,
            "enable_crashreporter": False, "fast_shutdown": True,
            "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/fsWatcherEnabled=false",
                           f"--/log/file={runtime / 'visualization.log'}"],
        })
    try:
        from legoscene.navigation.visualization import visualize_tasks

        info = visualize_tasks(args.tasks, output, episode_ids=args.episode_id,
                               frames_per_action=args.frames_per_action, fps=args.fps)
        print(f"[Visualization] {len(info['episodes'])} episodes → {output / 'trajectories.usda'}", flush=True)
        if app:
            render_overview(app, output, info["camera"])
    finally:
        if app:
            error = sys.exc_info()[1]
            if error is not None:
                print(f"[Visualization failed] {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                os._exit(1)
            app.close()


if __name__ == "__main__":
    main()
