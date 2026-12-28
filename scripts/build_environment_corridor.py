"""Extract scene volumes along a ground path or label existing 3-D rollouts on CPU."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from legoscene.navigation.spatial.environment_labels import from_ground_path, label_datasets, load_environment
from legoscene.navigation.spatial.io import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/navigation.spatial.xyz.scene02.unified.json"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ground-path", type=Path, help="JSON array of world ground XYZ points in metres")
    mode.add_argument(
        "--dataset", action="append", type=Path, help="3-D dataset root, repeat for multiple datasets"
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory outside source datasets")
    args = parser.parse_args()
    builder, digest = load_environment(args.config)
    if args.ground_path:
        spec = from_ground_path(builder, digest, read(args.ground_path), args.output)
        print(len(spec["cells"]), "environment volumes in", args.output)
    else:
        summary = label_datasets(builder, digest, args.dataset, args.output)
        print(
            summary["episode_count"],
            "episodes,",
            summary["state_count"],
            "states,",
            summary["environment_uncovered_state_count"],
            "uncovered. Summary in",
            args.output / "summary.json",
        )


if __name__ == "__main__":
    main()
