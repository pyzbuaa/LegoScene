"""Retrieve upstream Objaverse-THOR features and convert selected candidates."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from legoscene.assets import AssetQuery
from legoscene.assets.config import load_asset_catalog
from legoscene.assets.objaverse import ObjaverseThorCatalog
from legoscene.scene.common import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="English object name and description")
    parser.add_argument("--scene-config", default="config/scene.objaverse.example.json")
    parser.add_argument("--output", required=True, help="Run directory containing converted assets and retrieval.json")
    parser.add_argument("--mount", choices=("FLOOR", "WALL", "CEILING", "SURFACE", "FREE"))
    parser.add_argument("--size-m", nargs=3, type=float)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    catalog = load_asset_catalog(args.scene_config)
    if not isinstance(catalog, ObjaverseThorCatalog):
        parser.error("scene-config must select Objaverse-THOR")
    query = AssetQuery(mount=args.mount, target_dimensions_m=args.size_m, limit=args.limit)
    catalog.prepare_run(args.output)
    hits = catalog.retriever.search("a 3D model of " + args.text, query)
    rows = [{**hit.model_dump(exclude={"record"}), "asset_id": hit.record.asset_id,
             "category": hit.record.category, "description": hit.record.description,
             "dimensions_m": hit.record.dimensions_m, "usd": str(catalog.resolve_usd(hit.record.asset_id))}
            for hit in hits]
    output = Path(args.output).resolve() / "retrieval.json"
    save_json(output, {"text": args.text, "query": query.model_dump(),
                       "retrieval": catalog.retriever.info, "candidates": rows})
    print(json.dumps({"output": str(output), "candidates": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
