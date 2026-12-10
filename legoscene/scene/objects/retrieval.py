"""MANSION CLIP/SBERT retrieval over the configured local feature catalog."""
import numpy as np
import torch
import torch.nn.functional as F
from ...assets.features import FeatureEncoder
from ...assets.objaverse import ObjaverseThorCatalog
from ...progress import step
from .metadata import get_bbox_dims, catalog_database


class ObjectRetriever:
    def __init__(self, catalog):
        index = getattr(catalog, "retriever", None)
        if index is None:
            raise ValueError("MANSION object selection requires CLIP/SBERT features in assets.features")
        self.index = index
        self.catalog = catalog
        self.database = catalog_database(catalog)
        if isinstance(catalog, ObjaverseThorCatalog):
            images = index.raw_image_features
            texts = index.text_features
            uids = index.asset_ids
        else:
            images = index.arrays["image_features"]
            texts = index.arrays["text_features"]
            uids = index.arrays["asset_ids"]
        rows = [i for i, uid in enumerate(uids) if uid in self.database]
        self.asset_ids = [str(uids[i]) for i in rows]
        self.clip_features = F.normalize(torch.from_numpy(np.asarray(images[rows], dtype=np.float32)), p=2, dim=-1)
        self.sbert_features = torch.from_numpy(np.asarray(texts[rows], dtype=np.float32))
        self.retrieval_threshold = index.threshold
        self.use_text = True
        self._ready = False

    def _load_encoder(self):
        if self._ready:
            return
        if self.index.encoder is None:
            with step("加载 CLIP/SBERT 检索模型", heartbeat=True, stage="资产选型", substage="模型加载"):
                self.index.encoder = FeatureEncoder(device=self.index.device, offline=True)
        encoder = self.index.encoder
        self.clip_model = encoder.clip_model
        self.clip_tokenizer = lambda queries: encoder.clip_tokenizer(queries).to(encoder.device)
        self.sbert_model = encoder.sbert_model
        self.clip_features = self.clip_features.to(encoder.device)
        self.sbert_features = self.sbert_features.to(encoder.device)
        self._ready = True

    def retrieve(self, queries, threshold=28):
        self._load_encoder()
        return self._retrieve(queries, threshold)

    def _retrieve(self, queries, threshold=28):
        with torch.no_grad():
            query_feature_clip = self.clip_model.encode_text(
                self.clip_tokenizer(queries)
            )

            query_feature_clip = F.normalize(query_feature_clip, p=2, dim=-1)

        clip_similarities = 100 * torch.einsum(
            "ij, lkj -> ilk", query_feature_clip, self.clip_features
        )
        clip_similarities = torch.max(clip_similarities, dim=-1).values

        query_feature_sbert = self.sbert_model.encode(
            queries, convert_to_tensor=True, show_progress_bar=False
        )
        sbert_similarities = query_feature_sbert @ self.sbert_features.T

        if self.use_text:
            similarities = clip_similarities + sbert_similarities
        else:
            similarities = clip_similarities

        threshold_indices = torch.where(clip_similarities > threshold)

        unsorted_results = []
        for query_index, asset_index in zip(*threshold_indices):
            score = similarities[query_index, asset_index].item()
            unsorted_results.append((self.asset_ids[asset_index], score))

        # Sorting the results in descending order by score
        results = sorted(unsorted_results, key=lambda x: x[1], reverse=True)

        return results


    def compute_size_difference(self, target_size, candidates):
        candidate_sizes = []
        for uid, _ in candidates:
            size = get_bbox_dims(self.database[uid])
            size_list = [size["x"] * 100, size["y"] * 100, size["z"] * 100]
            size_list.sort()
            candidate_sizes.append(size_list)

        candidate_sizes = torch.tensor(candidate_sizes)

        target_size_list = list(target_size)
        target_size_list.sort()
        target_size = torch.tensor(target_size_list)

        size_difference = abs(candidate_sizes - target_size).mean(axis=1) / 100
        size_difference = size_difference.tolist()

        candidates_with_size_difference = []
        for i, (uid, score) in enumerate(candidates):
            candidates_with_size_difference.append(
                (uid, score - size_difference[i] * 10)
            )

        # sort the candidates by score
        candidates_with_size_difference = sorted(
            candidates_with_size_difference, key=lambda x: x[1], reverse=True
        )

        return candidates_with_size_difference
