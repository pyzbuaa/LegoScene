"""Export portable legoscene.vln_dataset.v1 data from saved task/observation/instruction outputs."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from legoscene.navigation.dataset import export_dataset, validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", nargs=3, metavar=("TASKS", "OBSERVATIONS", "INSTRUCTIONS"),
                        help="Source stage directories; repeat for additional scenes/floors")
    parser.add_argument("--output", help="New dataset directory")
    parser.add_argument("--scene-splits", help="Optional JSON with train/val/test lists of scene IDs; default all train")
    parser.add_argument("--verify", help="Validate an exported dataset without its original source directories")
    args = parser.parse_args()
    if args.verify:
        if args.source or args.output or args.scene_splits:
            parser.error("--verify cannot be combined with export arguments")
        print(json.dumps(validate_dataset(args.verify), ensure_ascii=False), flush=True)
        return
    if not args.source or not args.output:
        parser.error("export requires --source and --output")
    splits = json.loads(Path(args.scene_splits).read_text()) if args.scene_splits else None
    metadata = export_dataset(args.source, args.output, splits=splits)
    print(f"[Dataset] {metadata['episode_count']} episodes, {metadata['frame_count']} frames, {metadata['scene_count']} scenes → {Path(args.output).resolve()}", flush=True)


if __name__ == "__main__":
    main()
