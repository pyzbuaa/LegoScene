from pathlib import Path

import pytest

from legoscene.navigation.spatial.io import file_hash, read, seal, write
from legoscene.navigation.spatial.pipeline import MAP_SCHEMA
from legoscene.navigation.spatial.scene_catalog import resolve_scenes


def building(root, name, indices=(1, 2)):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "scene.usda").write_text("#usda 1.0\n")
    floors = []
    for index in indices:
        path = directory / f"floor_{index}/scene.json"
        path.parent.mkdir()
        write(path, {"floor_index": index, "elevation_m": (index - 1) * 3.2})
        floors.append(str(path.relative_to(root)))
    return {"id": name, "usd": str(Path(name) / "scene.usda"), "floors": floors}


def navigation(root, entry, *, semantic=True):
    folder = root / "map"
    folder.mkdir()
    graph = folder / "support_graph.npz"
    graph.write_bytes(b"test graph")
    usd = root / entry["usd"]
    floors = [str(root / name) for name in entry["floors"]] if semantic else []
    meta = seal({"schema_version": MAP_SCHEMA, "planner": "usd_xyz_support_graph",
                 "scene_id": entry["id"], "scene_usd": str(usd),
                 "semantic_scene_files": floors,
                 "levels": [{"floor_index": 2, "ground_elevation_m": 3.2},
                            {"floor_index": 1, "ground_elevation_m": 0.}],
                 "input_sha256": {str(usd): file_hash(usd)},
                 "output_sha256": {graph.name: file_hash(graph)}})
    write(folder / "metadata.json", meta)
    return folder


def test_explicit_scenes_resolve_all_paths_and_sort_by_number(tmp_path):
    entry = building(tmp_path, "tower", (10, 2, 1))
    scene, = resolve_scenes({"scenes": [entry]}, tmp_path)
    assert scene == {"id": "tower", "split": "train", "levels": [1, 2, 10],
                     "floors": [str(tmp_path / "tower" / f"floor_{i}/scene.json") for i in (1, 2, 10)],
                     "usd": str(tmp_path / "tower/scene.usda"), "navigation": None}


def test_discovery_keeps_all_buildings_and_defaults_to_train(tmp_path):
    for i in range(12):
        building(tmp_path / "train", f"house_{i:02}", (1,))
    building(tmp_path / "val", "office")
    building(tmp_path / "test", "reserved")
    (tmp_path / "prepared_scene").mkdir()
    (tmp_path / "prepared_scene/scene.usda").write_text("#usda 1.0")
    spec = {"scene_root": "."}
    assert [s["id"] for s in resolve_scenes(spec, tmp_path)] == [f"house_{i:02}" for i in range(12)]
    assert [s["id"] for s in resolve_scenes(dict(spec, split="val"), tmp_path)] == ["office"]
    assert [s["id"] for s in resolve_scenes(dict(spec, split="test"), tmp_path)] == ["reserved"]


@pytest.mark.parametrize("source", [{"acceptance": "nested/acceptance.json"}, {"scene_root": "."}])
def test_only_passed_acceptance_runs_even_if_batch_was_interrupted(tmp_path, source):
    directory = tmp_path / "nested"
    building(directory / "runs", "acceptance_01")
    building(directory / "runs", "acceptance_02")
    write(directory / "acceptance.json", {"passed": False, "runs": [
        {"exit_code": 0, "passed": True, "errors": [], "scene_usd": "runs/acceptance_01/scene.usda"},
        {"exit_code": 0, "passed": False, "scene_usd": "runs/acceptance_02/scene.usda"},
        {"exit_code": 1, "passed": False}]})
    scene, = resolve_scenes(source, tmp_path)
    assert scene["id"] == "acceptance_01"
    assert scene["levels"] == [1, 2]


def test_split_manifest_validates_all_ids_before_filtering(tmp_path):
    rows = [building(tmp_path, name) for name in ("a", "b", "c")]
    splits = {"train": ["a"], "val": ["b"], "test": ["c"]}
    write(tmp_path / "splits.json", splits)
    spec = {"scenes": rows, "scene_splits": "splits.json", "split": "val"}
    selected, = resolve_scenes(spec, tmp_path)
    assert (selected["id"], selected["split"]) == ("b", "val")
    with pytest.raises(ValueError, match="multiple splits"):
        resolve_scenes(dict(spec, scene_splits=dict(splits, test=["c", "a"])), tmp_path)
    with pytest.raises(ValueError, match="exactly"):
        resolve_scenes(dict(spec, scene_splits=dict(splits, train=[])), tmp_path)
    rows[-1]["split"] = "train"
    with pytest.raises(ValueError, match="Conflicting"):
        resolve_scenes(spec, tmp_path)


@pytest.mark.parametrize("change_id", [False, True])
def test_aliases_never_cross_splits(tmp_path, change_id):
    first = building(tmp_path, "a")
    second = dict(first, id="alias" if change_id else "a", split="test")
    with pytest.raises(ValueError, match="Duplicate building"):
        resolve_scenes({"scenes": [first, second]}, tmp_path)


@pytest.mark.parametrize("index,elevation", [(1, 3.2), (2, 0), (2, -3), (2, True), (3, 3.2)])
def test_bad_floor_metadata(tmp_path, index, elevation):
    entry = building(tmp_path, "a")
    write(tmp_path / entry["floors"][1], {"floor_index": index, "elevation_m": elevation})
    with pytest.raises(ValueError, match="[Ff]loor"):
        resolve_scenes({"scenes": [entry]}, tmp_path)


def test_missing_floor_file_is_reported(tmp_path):
    entry = building(tmp_path, "a")
    (tmp_path / entry["floors"][0]).unlink()
    with pytest.raises(ValueError, match="Missing.*floor_1"):
        resolve_scenes({"scene_root": "."}, tmp_path)


@pytest.mark.parametrize("semantic", [True, False])
def test_existing_map_uses_identity_and_graph_hash(tmp_path, semantic):
    entry = building(tmp_path, "a")
    folder = navigation(tmp_path, entry, semantic=semantic)
    spec = {"scenes": [{"navigation": "map"}]}
    row, = resolve_scenes(spec, tmp_path)
    assert row["navigation"] == str(folder) and row["levels"] == [1, 2]
    assert row["floors"] == ([str(tmp_path / f) for f in entry["floors"]] if semantic else [])
    with pytest.raises(ValueError, match="scene_id"):
        resolve_scenes({"scenes": [{"navigation": "map", "id": "other"}]}, tmp_path)
    (folder / "support_graph.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Input changed"):
        resolve_scenes(spec, tmp_path)


def test_map_and_source_cannot_be_assigned_to_different_splits(tmp_path):
    entry = building(tmp_path, "tower")
    folder = navigation(tmp_path, entry)
    wrapper = folder / "prepared_scene"
    wrapper.mkdir()
    (wrapper / "scene.usda").write_text("#usda 1.0")
    write(wrapper / "preparation.json", {"source_usd": str(tmp_path / entry["usd"])})
    meta = read(folder / "metadata.json")
    meta.pop("identity")
    meta["scene_usd"] = str(wrapper / "scene.usda")
    write(folder / "metadata.json", seal(meta))
    with pytest.raises(ValueError, match="Duplicate building"):
        resolve_scenes({"scenes": [dict(entry, id="other"), {"navigation": "map", "split": "test"}]}, tmp_path)
