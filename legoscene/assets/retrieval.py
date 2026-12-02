"""MANSION's CLIP/SBERT ranking with ArtVIP measurement and installation filters."""

import json
import math
from pathlib import Path

import numpy as np

from .artvip import file_hash
from .features import CLIP_MODEL, CLIP_PRETRAINED, SBERT_MODEL, FeatureEncoder, load_features
from .models import RetrievalResult
from ..progress import step


class SemanticResult(RetrievalResult):
    # Higher scores are better; the structured catalog's score is an ascending cost.
    clip_score: float
    text_score: float
    size_penalty: float
    best_view_id: str


class MansionRetriever:
    def __init__(self, catalog, feature_dir, *, metadata, threshold=28, device="auto", encoder=None):
        self.arrays, self.info = load_features(feature_dir)
        if file_hash(Path(metadata)) != self.info.get("source_metadata_sha256"):
            raise ValueError("Feature metadata is stale; extract features from the configured annotation JSON")
        models = self.info["models"]
        if (models.get("clip_model"), models.get("clip_pretrained"), models.get("sbert_model")) != (
                CLIP_MODEL, CLIP_PRETRAINED, SBERT_MODEL):
            raise ValueError("Feature models do not match the MANSION CLIP/SBERT configuration")
        for entry in self.info["assets"]:
            record = catalog.records.get(entry["asset_id"])
            if (record is None or entry["content_hash"] != record.content_hash
                    or entry["text"] != f"{record.category}. {' '.join(record.description.split())}"):
                raise ValueError("Feature metadata does not match catalog asset IDs, sources and descriptions")
        if not math.isfinite(threshold) or not 0 <= threshold <= 100:
            raise ValueError("CLIP threshold must be finite and between 0 and 100")
        self.catalog, self.threshold, self.device = catalog, threshold, device
        self.encoder = encoder

    def search(self, text, query):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A nonempty retrieval query is required")
        eligible = {hit.record.asset_id: hit for hit in self.catalog._candidates(query)
                    if hit.record.geometry_metadata is not None and hit.record.annotation_evidence
                    and all(hit.record.checks.get(key) == "PASSED" for key in
                            ("geometry", "dependencies", "annotation"))}
        if not eligible:
            return []
        if self.encoder is None:
            with step("加载 CLIP/SBERT 检索模型", heartbeat=True):
                self.encoder = FeatureEncoder(device=self.device, offline=True)
        keys = ("clip_model", "clip_pretrained", "sbert_model", "clip_revision", "sbert_revision", "clip_checkpoint_sha256",
                "sbert_weights_sha256", "clip_preprocess")
        if any(json.dumps(self.encoder.metadata.get(key), sort_keys=True) !=
               json.dumps(self.info["models"].get(key), sort_keys=True) for key in keys):
            raise ValueError("Query encoder weights or preprocessing do not match the feature index")
        clip, sbert = self.encoder.encode_queries([text])
        clip, sbert = np.asarray(clip), np.asarray(sbert)
        if (clip.shape != (1, self.arrays["image_features"].shape[-1])
                or sbert.shape != (1, self.arrays["text_features"].shape[-1])
                or not np.isfinite(clip).all() or not np.isfinite(sbert).all()
                or not np.allclose(np.linalg.norm(clip, axis=-1), 1, atol=1e-4)
                or np.linalg.norm(sbert) < 1e-10):
            raise ValueError("Invalid query embedding shapes, values or CLIP normalization")
        view_scores = 100 * np.einsum("qd,nvd->qnv", clip, self.arrays["image_features"])[0]
        clip_scores = view_scores.max(axis=-1)
        text_scores = (sbert @ self.arrays["text_features"].T)[0]
        results = []
        for row, asset_id in enumerate(self.arrays["asset_ids"]):
            if asset_id not in eligible or clip_scores[row] <= self.threshold:
                continue
            hit = eligible[asset_id]
            penalty = 0.0
            if query.target_dimensions_m is not None:
                penalty = 10 * float(np.mean(np.abs(
                    np.sort(hit.record.dimensions_m) - np.sort(query.target_dimensions_m))))
            results.append(SemanticResult(
                record=hit.record, score=float(clip_scores[row] + text_scores[row]) - penalty,
                dimensional_status=hit.dimensional_status,
                clip_score=float(clip_scores[row]), text_score=float(text_scores[row]), size_penalty=penalty,
                best_view_id=self.info["view_order"][int(view_scores[row].argmax())],
            ))
        return sorted(results, key=lambda hit: (-hit.score, hit.record.asset_id))[:query.limit]
