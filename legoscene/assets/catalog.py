"""JSON asset catalog and deterministic structured candidate retrieval."""

from __future__ import annotations

import math
from pathlib import Path

from .models import AssetManifest, AssetQuery, RetrievalResult, normalize_label


class AssetCatalog:
    def __init__(self, manifest: AssetManifest, root: str | Path):
        self.manifest = manifest
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"Asset root is not a directory: {self.root}")
        self.records = {record.asset_id: record for record in manifest.assets}
        self.retriever = None

    @classmethod
    def from_json(cls, path: str | Path, *, root: str | Path | None = None):
        path = Path(path).expanduser().resolve()
        manifest = AssetManifest.model_validate_json(path.read_text(encoding="utf-8"))
        if root is None:
            root = Path(manifest.source_root).expanduser()
            if not root.is_absolute():
                root = path.parent / root
        return cls(manifest, root)

    def get(self, asset_id: str):
        return self.records[asset_id]

    def resolve_usd(self, asset_id: str) -> Path:
        path = (self.root / self.get(asset_id).usd_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Asset path escapes its root: {asset_id}")
        if not path.is_file():
            raise FileNotFoundError(f"Asset USD is missing: {path}")
        return path

    def search(self, query: AssetQuery) -> list[RetrievalResult]:
        return sorted(self._candidates(query), key=lambda result: (result.score, result.record.asset_id))[:query.limit]

    def _candidates(self, query: AssetQuery) -> list[RetrievalResult]:
        results = []
        category = normalize_label(query.category) if query.category else None
        tags = {normalize_label(tag) for tag in query.tags}
        styles = {normalize_label(tag) for tag in query.style_tags}
        for record in self.records.values():
            if record.admission_status == "REJECTED" or (
                record.admission_status == "COLD" and not query.include_cold
            ):
                continue
            if query.asset_id is not None and record.asset_id != query.asset_id:
                continue
            if category is not None and record.category != category:
                continue
            if not tags <= {normalize_label(tag) for tag in record.tags}:
                continue
            if query.mount is not None and record.placement_metadata.mount != query.mount:
                continue
            dimensions = record.dimensions_m
            size_requested = query.max_dimensions_m is not None or query.target_dimensions_m is not None
            if dimensions is None and size_requested:
                continue
            score = 0.0
            if dimensions is not None:
                orientations = [dimensions]
                if query.allow_rotation:
                    orientations.append((dimensions[1], dimensions[0], dimensions[2]))
                if query.max_dimensions_m is not None:
                    orientations = [size for size in orientations if all(
                        value <= maximum for value, maximum in zip(size, query.max_dimensions_m)
                    )]
                    if not orientations:
                        continue
                if query.target_dimensions_m is not None:
                    score = min(sum(abs(math.log(value / target)) for value, target in
                                    zip(size, query.target_dimensions_m)) / 3 for size in orientations)
            if styles:
                labels = {normalize_label(tag) for tag in record.style_tags}
                score += 1.0 if not labels else 2.0 * (1 - len(styles & labels) / len(styles))
            status = "unknown" if dimensions is None else "metadata_match" if size_requested else "not_checked"
            results.append(RetrievalResult(record=record, score=score, dimensional_status=status))
        return results
