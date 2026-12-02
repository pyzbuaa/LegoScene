"""Query ArtVIP with MANSION CLIP/SBERT retrieval without calling an LLM."""

import argparse
import json

from legoscene.assets import AssetQuery
from legoscene.assets.config import load_asset_catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="English object name and description")
    parser.add_argument("--scene-config", default="config/scene.json")
    parser.add_argument("--mount", choices=("FLOOR", "WALL", "CEILING", "SURFACE", "FREE"))
    parser.add_argument("--size-m", nargs=3, type=float)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    catalog = load_asset_catalog(args.scene_config)
    if catalog is None or catalog.retriever is None:
        parser.error("Set assets.metadata and assets.features in the scene configuration")
    hits = catalog.retriever.search("a 3D model of " + args.text, AssetQuery(
        mount=args.mount, target_dimensions_m=args.size_m, limit=args.limit))
    print(json.dumps([{
        "asset_id": hit.record.asset_id, "category": hit.record.category,
        "description": hit.record.description, "dimensions_m": hit.record.dimensions_m,
        "functional_front_axis": hit.record.placement_metadata.functional_front_axis,
        "score": hit.score, "clip_score": hit.clip_score, "text_score": hit.text_score,
        "size_penalty": hit.size_penalty, "best_view_id": hit.best_view_id,
    } for hit in hits], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
