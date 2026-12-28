"""Create a two-level USD fixture and four action requests for CPU planning."""
import argparse
import json
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics


def make_demo(folder):
    folder.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(folder / "scene.usda"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    def box(name, center, size):
        cube = UsdGeom.Cube.Define(stage, "/World/" + name)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(center)
        cube.AddScaleOp().Set(size)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    # Two level platforms connected by ten 5 cm risers.
    box("Floor_1/Floors/Lower", (-3, 0, -0.05), (6, 6, 0.1))
    for i in range(10):
        box(f"Stairs/Step{i}", (0.32 * (i + 0.5), 0, 0.05 * i), (0.32, 2.4, 0.1))
    box("Floor_2/Floors/Upper", (5.2, 0, 0.45), (4, 6, 0.1))

    # A low table with 44 cm of clear height and space to crouch on either side.
    table = "Floor_1/Objects/coffee_table_0/"
    box(table + "Top", (-3.6, 0, 0.47), (2, 0.8, 0.06))
    for i, x in enumerate((-4.5, -2.7)):
        box(table + f"Panel{i}", (x, 0, 0.22), (0.08, 0.8, 0.44))
    stage.GetRootLayer().Save()

    floors = []
    for i, z in enumerate((0.0, 0.5), start=1):
        floors.append(f"floor_{i}.json")
        metadata = {"floor_index": i, "elevation_m": z}
        (folder / floors[-1]).write_text(json.dumps(metadata) + "\n", encoding="utf-8")
    batch = {
        "scenes": [{"id": "two_levels", "usd": "scene.usda", "floors": floors}],
        "actions": {"flat": 1, "upstairs": 1, "downstairs": 1, "under_table": 1},
        "seed": 1025,
        "candidate_factor": 1,
        "round_size": 1,
    }
    (folder / "batch.json").write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the USD and planning inputs")
    make_demo(parser.parse_args().output.resolve())
