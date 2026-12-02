"""Discover and register ArtVIP model entries without changing source assets."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from ..progress import message, step
from .models import AssetManifest, AssetRecord

USD_EXTENSIONS = {".usd", ".usda", ".usdc", ".usdz"}
IGNORED_DIRECTORIES = {".cache", "resource", "origin"}
# Specific phrases precede broad categories; these remain unreviewed path hints.
CATEGORY_HINTS = (
    ("desk lamp", ("desk lamp",)),
    ("fan", ("table fan", "standing fan")),
    ("laptop", ("laptop",)),
    ("clock", ("clock",)),
    ("book", ("book", "notebook")),
    ("faucet", ("faucet",)),
    ("bedside table", ("bedside table", "bedsidetable", "nightstand")),
    ("coffee table", ("coffee table", "tea table", "teatable")),
    ("dining table", ("dining table", "diningtable")),
    ("wardrobe", ("wardrobe",)),
    ("sofa", ("sofa", "couch")),
    ("refrigerator", ("refrigerator", "fridge")),
    ("washing machine", ("washing machine",)),
    ("dishwasher", ("dishwasher",)),
    ("microwave", ("microwave",)),
    ("counter", ("counter", "countertop")),
    ("cabinet", ("cabinet", "cupboard")),
    ("desk", ("desk",)),
    ("bed", ("bed",)),
    ("chair", ("chair", "armchair")),
    ("table", ("table", "roundtable", "smalltable")),
    ("bookshelf", ("bookshelf", "bookcase")),
    ("toilet", ("toilet",)),
    ("sink", ("sink",)),
    ("lamp", ("lamp",)),
    ("trash can", ("trash can", "trashcan")),
    ("plant", ("potted plant", "pottedplant")),
)


def infer_category(relative_path: Path) -> str:
    text = " " + re.sub(r"[^a-z]+", " ", relative_path.with_suffix("").as_posix().casefold()).strip() + " "
    if "loft bed with desk" in text or "bed and table" in text:
        return "unknown"
    for category, hints in CATEGORY_HINTS:
        if any(" " + hint + " " in text for hint in hints):
            return category
    return "unknown"


def discover_artvip(root: str | Path) -> list[Path]:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"ArtVIP root is not a directory: {root}")
    paths = []
    for directory, folders, files in os.walk(root):
        folders[:] = [name for name in folders if name.casefold() not in IGNORED_DIRECTORIES]
        for name in files:
            path = Path(directory) / name
            if name.startswith("model_") and path.suffix.casefold() in USD_EXTENSIONS:
                if not path.resolve().is_relative_to(root):
                    raise ValueError(f"ArtVIP entry escapes its root: {path}")
                paths.append(path.relative_to(root))
    return sorted(paths)


def file_hash(path: Path) -> str:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Asset changed during registration: {path}")
    return "sha256:" + digest.hexdigest()


def register_artvip(root: str | Path, *, measure: bool = False, limit: int | None = None) -> AssetManifest:
    root = Path(root).expanduser().resolve()
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer")
    if measure:
        from .usd import measure_record, require_usd
        require_usd()
    paths = discover_artvip(root)
    if limit is not None:
        paths = paths[:limit]
    records = []
    ids = set()
    with step("ArtVIP 注册", heartbeat=True):
        for index, relative_path in enumerate(paths, 1):
            asset_id = "artvip:" + relative_path.with_suffix("").as_posix()
            if asset_id in ids:
                raise ValueError(f"Duplicate asset ID: {asset_id}")
            ids.add(asset_id)
            category = infer_category(relative_path)
            record = AssetRecord(
                asset_id=asset_id,
                usd_path=relative_path.as_posix(),
                content_hash=file_hash(root / relative_path),
                display_name=relative_path.stem.removeprefix("model_"),
                category=category,
                category_source="path_hint" if category != "unknown" else "unknown",
                checks={"dependencies": "NOT_CHECKED", "geometry": "NOT_CHECKED", "physics": "NOT_CHECKED"},
            )
            if measure:
                record = measure_record(record, root)
            records.append(record)
            if index % 50 == 0 or index == len(paths):
                message(f"已注册 {index}/{len(paths)}")
    return AssetManifest(source_root=str(root), assets=records)


def write_manifest(manifest: AssetManifest, output: str | Path) -> Path:
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    return output
