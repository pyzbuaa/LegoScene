"""Render independent source-material asset views using Isaac Sim's python.sh."""

import argparse
import json
import os
import sys
from pathlib import Path

# Isaac Sim runs its own Python rather than the project's editable installation.
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / ".cache" / "isaac-python"))

from legoscene.assets import AssetCatalog
from legoscene.assets.artvip import file_hash
from legoscene.assets.views import VIEW_SCHEMA, load_render_views, render_identity, view_folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", help="Measured asset metadata JSON")
    parser.add_argument("--root", help="Override source root")
    parser.add_argument("--evidence-dir", default=".cache/resources/artvip-evidence")
    parser.add_argument("--asset-id", action="append", help="Render only this asset ID; may be repeated")
    parser.add_argument("--limit", type=int, help="Limit the selected records")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--settle-frames", type=int, default=200)
    parser.add_argument("--force", action="store_true", help="Regenerate otherwise valid cached views")
    args = parser.parse_args()
    if args.resolution < 64 or args.settle_frames < 1 or (args.limit is not None and args.limit < 1):
        parser.error("resolution must be >=64; settle-frames and limit must be positive")
    catalog = AssetCatalog.from_json(args.metadata, root=args.root)
    records = list(catalog.records.values())
    if args.asset_id:
        unknown = set(args.asset_id) - catalog.records.keys()
        if unknown:
            parser.error("Unknown asset IDs: " + ", ".join(sorted(unknown)))
        records = [record for record in records if record.asset_id in args.asset_id]
    if args.limit is not None:
        records = records[:args.limit]
    output = Path(args.evidence_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {"total": len(records), "rendered": 0, "reused": 0, "skipped": 0, "failed": 0, "issues": {}}
    pending = []
    for record in records:
        if (record.geometry_metadata is None or record.checks.get("geometry") != "PASSED"
                or record.checks.get("dependencies") != "PASSED"):
            report["skipped"] += 1
            report["issues"][record.asset_id] = "geometry_or_dependencies_not_ready"
            continue
        if not args.force:
            try:
                _, cached = load_render_views(record, catalog.root, output)
                if cached.get("resolution") == args.resolution:
                    report["reused"] += 1
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                pass
        pending.append(record)

    if pending:
        from isaacsim import SimulationApp

        runtime = Path(".cache/isaac-render").resolve()
        runtime.mkdir(parents=True, exist_ok=True)
        # Keep custom CLI options out of Kit and its caches/logs in the workspace.
        sys.argv = [sys.argv[0], "--portable-root", str(runtime)]
        app = SimulationApp({
            "headless": True, "renderer": "RayTracedLighting", "multi_gpu": False, "active_gpu": 0,
            "width": args.resolution, "height": args.resolution,
            "enable_crashreporter": False, "fast_shutdown": True,
            "extra_args": ["--/app/settings/persistent=false", f"--/log/file={runtime / 'render.log'}"],
        })
        try:
            render_assets(app, catalog.root, pending, output, args, report)
        finally:
            error = sys.exc_info()[1]
            if error is not None:
                report["failed"] += 1
                report["issues"]["runtime"] = f"{type(error).__name__}: {error}"
            # Isaac Sim 5.1 fast shutdown always exits with 0; persist failures first.
            write_report(output, report)
            if report["failed"]:
                sys.stderr.flush()
                os._exit(1)
            app.close()
    else:
        write_report(output, report)
    if report["failed"]:
        raise SystemExit(1)


def write_report(output, report):
    (output / "render_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def render_assets(app, root, records, output, args, report):
    import carb.settings
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import Tf

    from legoscene.assets.rendering import prepare_render_stage, save_contact_sheet, save_view_image

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/post/tonemap/op", 4)
    settings.set("/rtx/post/tonemap/filmIso", 200.0)
    settings.set("/rtx/post/tonemap/whitepoint", 6500.0)
    settings.set("/rtx/post/tonemap/enabled", True)
    settings.set("/rtx/post/backgroundZeroAlpha/enabled", True)
    settings.set("/rtx/post/backgroundZeroAlpha/backgroundComposite", False)
    rep.orchestrator.set_capture_on_play(False)
    context = omni.usd.get_context()
    for index, record in enumerate(records, 1):
        folder = view_folder(record, output)
        folder.mkdir(parents=True, exist_ok=True)
        receipt_path = folder / "render.json"
        receipt_path.unlink(missing_ok=True)
        print(f"[Render {index}/{len(records)}] {record.asset_id}", flush=True)
        try:
            identity = render_identity(record, root)
            info = prepare_render_stage(record, root, folder / "render_stage.usda")
            if not context.open_stage(str(folder / "render_stage.usda")):
                raise ValueError("Isaac Sim could not open preview stage")
            omni.timeline.get_timeline_interface().stop()
            for _ in range(args.settle_frames):
                app.update()
            views = []
            for view in info["views"]:
                print(f"[View {view['id']}] {record.asset_id}", flush=True)
                product = rep.create.render_product(view["camera"], (args.resolution, args.resolution))
                annotator = rep.annotators.get("rgb")
                annotator.attach(product)
                try:
                    for _ in range(32):
                        app.update()
                    # In 5.1 the first capture can precede the CPU RGB buffer becoming available.
                    for _ in range(3):
                        rep.orchestrator.step(delta_time=0.0, rt_subframes=32, pause_timeline=True)
                        pixels = annotator.get_data(device="cpu")
                        if getattr(pixels, "size", 0):
                            break
                    image = folder / f"{view['id']}.png"
                    quality = save_view_image(pixels, image, view["id"])
                    views.append({**view, "file": image.name, "sha256": file_hash(image), "quality": quality})
                finally:
                    annotator.detach()
                    product.destroy()
            save_contact_sheet(folder)
            if identity != render_identity(record, root):
                raise ValueError("Source dependencies changed during rendering")
            receipt = {**info, "schema_version": VIEW_SCHEMA, "identity": identity,
                       "renderer": "Isaac Sim RayTracedLighting", "resolution": args.resolution,
                       "settle_frames": args.settle_frames, "views": views}
            receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
            report["rendered"] += 1
        except (OSError, ValueError, RuntimeError, Tf.ErrorException) as exc:
            report["failed"] += 1
            report["issues"][record.asset_id] = f"{type(exc).__name__}: {exc}"
            print(f"[Render failed] {record.asset_id}: {exc}", flush=True)


if __name__ == "__main__":
    main()
