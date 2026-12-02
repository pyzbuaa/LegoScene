"""Prepare selected local Objaverse-THOR assets inside a scene output directory."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from legoscene.assets.config import load_asset_catalog
from legoscene.assets.objaverse import ObjaverseThorCatalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-config", default="config/scene.objaverse.example.json")
    parser.add_argument("--output", required=True, help="Scene output directory; assets are written beneath it")
    parser.add_argument("--asset-id", action="append", required=True)
    args = parser.parse_args()
    catalog = load_asset_catalog(args.scene_config)
    if not isinstance(catalog, ObjaverseThorCatalog):
        parser.error("scene-config must select Objaverse-THOR")
    catalog.prepare_run(args.output)
    for uid in dict.fromkeys(args.asset_id):
        record = catalog.prepare_asset(uid)
        print(json.dumps({"asset_id": uid, "usd": str(catalog.resolve_usd(uid)),
                          "dimensions_m": record.dimensions_m}, ensure_ascii=False))


if __name__ == "__main__":
    main()
