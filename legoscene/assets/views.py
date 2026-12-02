"""Identity and fixed camera conventions for offline material previews."""

import json
from pathlib import Path

from .artvip import file_hash

FRONT_BY_VIEW = {"A": "+Y", "B": "-Y", "C": "+X", "D": "-X"}
VIEW_OFFSETS = {
    "A": (0, 1, 0), "B": (0, -1, 0), "C": (1, 0, 0), "D": (-1, 0, 0),
    "E": (1, 1, .7), "F": (-1, -1, .7),
}
VIEW_SCHEMA = "legoscene.asset_views.v2"


def view_folder(record, output_dir):
    return Path(output_dir) / record.content_hash.removeprefix("sha256:") / "v2"


def render_identity(record, root):
    root = Path(root).resolve()
    source = root / record.usd_path
    if file_hash(source) != record.content_hash:
        raise ValueError(f"Source changed since measurement: {record.asset_id}")
    if (record.geometry_metadata is None or record.checks.get("geometry") != "PASSED"
            or record.checks.get("dependencies") != "PASSED"):
        raise ValueError(f"Asset needs successful measurement and dependencies: {record.asset_id}")
    dependencies = {source.resolve()} | {(root / path).resolve() for path in record.dependencies}
    return {
        "asset_id": record.asset_id,
        "content_hash": record.content_hash,
        "geometry": record.geometry_metadata.model_dump(mode="json", exclude={"support_surfaces"}),
        "dependencies": {str(path): file_hash(path) for path in sorted(dependencies)},
    }


def load_render_views(record, root, output_dir):
    folder = view_folder(record, output_dir)
    path = folder / "render.json"
    if not path.is_file():
        raise ValueError(f"Missing v2 previews; run scripts/render_artvip.py with Isaac Sim first: {record.asset_id}")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("schema_version") != VIEW_SCHEMA or receipt.get("identity") != render_identity(record, root):
        raise ValueError(f"Stale render identity; rerun scripts/render_artvip.py: {record.asset_id}")
    entries = receipt.get("views", [])
    if [entry.get("id") for entry in entries] != list(VIEW_OFFSETS):
        raise ValueError("Render must contain ordered independent views A through F")
    images = []
    for entry in entries:
        view_id = entry["id"]
        if entry.get("axis") != FRONT_BY_VIEW.get(view_id) or entry.get("file") != f"{view_id}.png":
            raise ValueError("Render view label/axis mismatch")
        image = folder / entry["file"]
        if not image.is_file() or file_hash(image) != entry.get("sha256"):
            raise ValueError(f"Missing or changed render image: {image}")
        images.append(image)
    if receipt.get("appearance") not in {"source_materials", "untextured_source"}:
        raise ValueError("Render must report whether source materials were present")
    return images, receipt
