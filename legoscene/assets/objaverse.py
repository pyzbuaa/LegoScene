"""Annotation retrieval and per-scene, on-demand Objaverse-THOR preparation."""

from __future__ import annotations

import gzip
import json
import math
import pickle
from pathlib import Path

from .artvip import file_hash, write_manifest
from .catalog import AssetCatalog
from .models import AssetManifest, AssetRecord, PlacementMetadata, normalize_label
from .objaverse_usd import SERIALIZED_SUFFIXES, convert_thor_asset, repair_converted_asset
from .usd import measure_record
from ..progress import message


def annotation_mount(annotation):
    # AssetRecord has one installation mode. Prefer floor furniture when the
    # upstream record permits several modes; retain all flags in annotation.json.
    return next((mount for flag, mount in (
        ("onFloor", "FLOOR"), ("onWall", "WALL"),
        ("onCeiling", "CEILING"), ("onObject", "SURFACE"),
    ) if annotation.get(flag) is True), "FREE")


def annotation_size(annotation):
    metadata = annotation.get("thor_metadata") or {}
    box = (metadata.get("assetMetadata") or {}).get("boundingBox")
    if box and all(isinstance(box.get(end), dict) and all(
            isinstance(box[end].get(axis), (int, float)) for axis in "xyz") for end in ("min", "max")):
        size = tuple(box["max"][axis] - box["min"][axis] for axis in "xzy")
    else:
        values = annotation.get("size")
        if not isinstance(values, list) or not all(isinstance(value, (int, float)) for value in values):
            return None
        size = tuple(value / 100 for value in values)
    return size if len(size) == 3 and all(math.isfinite(x) and x > 0 for x in size) else None


class ObjaverseThorCatalog(AssetCatalog):
    def __init__(self, metadata, root):
        self.metadata = Path(metadata).expanduser().resolve()
        self.source_root = Path(root).expanduser().resolve()
        with gzip.open(self.metadata, "rt", encoding="utf-8") as stream:
            annotations = json.load(stream)
        if not isinstance(annotations, dict):
            raise ValueError("Objaverse-THOR annotations must be an asset-ID dictionary")
        local = {path.name for path in self.source_root.iterdir() if path.is_dir()}
        self.annotations = {
            uid: value for uid, value in annotations.items()
            if uid in local and uid not in {".", ".."} and "/" not in uid and "\\" not in uid
            and isinstance(value, dict)
        }
        super().__init__(AssetManifest(source="Objaverse-THOR", source_root=".", assets=[]), root)
        self.run_root = None
        self.failures = {}

    def prepare_run(self, run_dir):
        run_dir = Path(run_dir).resolve()
        root = (run_dir / "assets").resolve()
        if not root.is_relative_to(run_dir):
            raise ValueError("Scene assets directory escapes its run directory")
        if self.run_root == root:
            return
        self.root = self.run_root = root
        self.records = {}
        self.failures = {}
        root.mkdir(parents=True, exist_ok=True)
        # Resuming this scene restores its own dependencies, not a shared cache.
        path = root / "manifest.json"
        if path.exists():
            manifest = AssetManifest.model_validate_json(path.read_text(encoding="utf-8"))
            if manifest.source != "Objaverse-THOR":
                raise ValueError("Scene asset manifest has a different source")
            self.records = {record.asset_id: record for record in manifest.assets}
            for record in self.records.values():
                if record.placement_metadata.functional_front_axis is None:
                    record.placement_metadata = record.placement_metadata.model_copy(update={
                        "functional_front_axis": "-Y" if record.asset_id == "toilet-suite" else "+Y",
                        "front_source": "mansion_toilet_suite" if record.asset_id == "toilet-suite" else "mansion_thor_zero_yaw",
                        "front_review_status": "UNREVIEWED"})
        self.save_manifest()

    def save_manifest(self):
        self.manifest = AssetManifest(source="Objaverse-THOR", source_root=".",
                                      assets=list(self.records.values()))
        write_manifest(self.manifest, self.root / "manifest.json")
        (self.root / "conversion_failures.json").write_text(
            json.dumps(self.failures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def inventory_summary(self):
        groups = {}
        for uid, annotation in self.annotations.items():
            category = normalize_label(annotation.get("category") or "unknown")
            mount = annotation_mount(annotation)
            key = category, mount
            if key not in groups:
                groups[key] = {"category": category, "mount": mount, "count": 0}
            groups[key]["count"] += 1
        return [groups[key] for key in sorted(groups)]

    def prepare_asset(self, uid):
        if self.run_root is None:
            raise ValueError("Bind Objaverse-THOR to a scene with prepare_run(run_dir) first")
        if uid in self.records:
            record = self.records[uid]
            path = self.root / record.usd_path
            if repair_converted_asset(path):
                record.content_hash = file_hash(path)
                self.save_manifest()
            return record
        annotation = self.annotations[uid]
        folder = (self.source_root / uid).resolve()
        if not folder.is_relative_to(self.source_root):
            raise ValueError(f"Asset directory escapes its root: {uid}")
        source = next((folder / (uid + suffix) for suffix in SERIALIZED_SUFFIXES
                       if (folder / (uid + suffix)).is_file()), None)
        if source is None:
            raise FileNotFoundError(f"No supported THOR mesh for {uid}: {SERIALIZED_SUFFIXES}")
        if not source.resolve().is_relative_to(self.source_root):
            raise ValueError(f"Asset mesh escapes its root: {uid}")
        output = self.root / uid
        convert_thor_asset(source, output)
        (output / "annotation.json").write_text(
            json.dumps(annotation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        record = AssetRecord(
            asset_id=uid, source="Objaverse-THOR", source_license=annotation.get("license") or "unknown",
            usd_path=f"{uid}/model.usdc", content_hash=file_hash(output / "model.usdc"),
            display_name=annotation.get("category") or uid,
            description=annotation.get("description") or annotation.get("description_auto") or "",
            category=annotation.get("category") or "unknown", category_source="upstream",
            annotation_evidence="Objaverse-THOR upstream annotation; see annotation.json",
            # MANSION treats the processed THOR object's zero yaw as +Z in Unity,
            # hence +Y after conversion. This convention is not a visual review.
            placement_metadata=PlacementMetadata(
                mount=annotation_mount(annotation), mount_source="upstream",
                functional_front_axis="-Y" if uid == "toilet-suite" else "+Y",
                front_source="mansion_toilet_suite" if uid == "toilet-suite" else "mansion_thor_zero_yaw"),
        )
        record = measure_record(record, self.root)
        if record.checks.get("geometry") != "PASSED" or record.checks.get("dependencies") != "PASSED":
            raise ValueError("Converted asset measurement failed: " + "; ".join(record.issues))
        self.records[uid] = record
        self.save_manifest()
        return record

    def search(self, query):
        if self.run_root is None:
            raise ValueError("Bind Objaverse-THOR to a scene with prepare_run(run_dir) first")
        category = normalize_label(query.category) if query.category else None
        ranked = []
        for uid, annotation in self.annotations.items():
            if uid in self.failures or (query.asset_id is not None and uid != query.asset_id):
                continue
            if category and normalize_label(annotation.get("category") or "unknown") != category:
                continue
            if query.mount and annotation_mount(annotation) != query.mount:
                continue
            size = annotation_size(annotation)
            cost = 0.0
            if size and query.target_dimensions_m:
                orientations = [size, (size[1], size[0], size[2])] if query.allow_rotation else [size]
                cost = min(sum(abs(math.log(a / b)) for a, b in zip(s, query.target_dimensions_m)) / 3
                           for s in orientations)
            ranked.append((cost, uid))
        results = list(self.prepare_candidates([uid for _, uid in sorted(ranked)], query))
        return sorted(results, key=lambda result: (result.score, result.record.asset_id))

    def prepare_candidates(self, asset_ids, query):
        from pxr import Tf

        if self.run_root is None:
            raise ValueError("Bind Objaverse-THOR to a scene with prepare_run(run_dir) first")
        prepared = 0
        for uid in asset_ids[:2 * query.limit]:
            if uid in self.failures:
                continue
            try:
                self.prepare_asset(uid)
            except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError, Tf.ErrorException) as exc:
                self.failures[uid] = f"{type(exc).__name__}: {exc}"
                message(f"跳过无法转换的 Objaverse-THOR 资产 {uid}: {exc}")
                self.save_manifest()
                continue
            measured_query = query.model_copy(update={"asset_id": uid, "mount": None})
            for hit in super().search(measured_query):
                if query.mount is not None:
                    placement = hit.record.placement_metadata.model_copy(update={"mount": query.mount})
                    hit.record = hit.record.model_copy(update={"placement_metadata": placement})
                prepared += 1
                yield hit
            if prepared >= query.limit:
                break
