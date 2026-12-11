import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_demo.sh"


@pytest.fixture
def demo(tmp_path):
    bin_dir = tmp_path / "fake bin"
    bin_dir.mkdir()
    # Execute preflight with real Python, replace only expensive pipeline entry points.
    stub = f"#!{sys.executable}\n" + '''
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
runner = Path(sys.argv[0]).name
if runner == "uv":
    args = args[args.index("python") + 1:]
if args[0] == "-":
    os.execv(sys.executable, [sys.executable, *args])
with open(os.environ["DEMO_CALLS"], "a") as stream:
    stream.write(json.dumps({"runner": runner, "args": args,
                             "run_name": os.getenv("PORTABLE_RUN_NAME"),
                             "no_timestamp": os.getenv("PORTABLE_NO_TIMESTAMP")}) + "\\n")
if Path(args[0]).name == os.getenv("DEMO_FAIL_STAGE"):
    sys.exit(7)
if args[0].endswith("sample_navigation.py"):
    output = Path(args[args.index("--output") + 1])
    output.mkdir(parents=True)
    (output / "episodes.jsonl").write_text("" if os.getenv("DEMO_EMPTY") else "{}\\n")
'''
    for name in ("uv", "python.sh"):
        path = bin_dir / name
        path.write_text(stub)
        path.chmod(0o755)
    scene_path = tmp_path / "scene config.json"
    scene_path.write_text(json.dumps({
        "building": {"requirement": "office", "floors": 2, "area_m2": 100,
                     "output_dir": str(tmp_path / "generated scenes")},
        "assets": {"source": "Objaverse-THOR", "metadata": "annotations.json.gz", "root": "assets"},
    }))
    llm_path = tmp_path / "llm.json"
    llm_path.write_text(json.dumps({"base_url": "https://example.com/v1", "model": "kimi-k2.6", "api_key": "test"}))
    env = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
           "ISAAC_SIM": str(bin_dir), "SCENE_CONFIG": str(scene_path), "LLM_CONFIG": str(llm_path),
           "NAV_CONFIG": str(ROOT / "config/navigation.example.json"),
           "SAMPLING_CONFIG": str(ROOT / "config/navigation.sampling.example.json"),
           "OBSERVATION_CONFIG": str(ROOT / "config/navigation.observation.example.json"),
           "RUN_NAME": "demo_test", "FLOOR": "2", "LANGUAGE": "en",
           "DEMO_CALLS": str(tmp_path / "calls.jsonl")}
    return env


def calls(env):
    path = Path(env["DEMO_CALLS"])
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("source", ["Objaverse-THOR", "ArtVIP", "procedural"])
def test_demo_runs_all_stages_with_matching_paths_and_environments(demo, tmp_path, source):
    config = Path(demo["SCENE_CONFIG"])
    scene = json.loads(config.read_text())
    if source == "procedural":
        del scene["assets"]
        scene["procedural"] = {"objects": []}
    else:
        scene["assets"]["source"] = source
    config.write_text(json.dumps(scene))
    result = subprocess.run(["bash", str(SCRIPT)], env=demo, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    rows = calls(demo)
    assert [Path(row["args"][0]).name for row in rows] == [
        "run.py", "build_navigation.py", "sample_navigation.py", "render_navigation.py",
        "generate_navigation_instructions.py", "export_navigation_dataset.py", "export_navigation_dataset.py"]
    assert [row["runner"] for row in rows] == ["uv", "python.sh", "python.sh", "python.sh", "uv", "uv", "uv"]
    assert rows[0]["run_name"] == "demo_test" and rows[0]["no_timestamp"] == "1"
    run_dir = Path(scene["building"]["output_dir"]) / "demo_test"
    assert rows[1]["args"][2] == str(run_dir / "floor_2/scene.json")
    assert rows[1]["args"][4] == str(run_dir / "scene.usda")
    sample = rows[2]["args"]
    if source == "procedural":
        assert "--asset-metadata" not in sample
    else:
        metadata = run_dir / "assets/manifest.json" if source == "Objaverse-THOR" else tmp_path / "annotations.json.gz"
        assert sample[sample.index("--asset-metadata") + 1] == str(metadata)
    assert sample[sample.index("--observation-config") + 1] == demo["OBSERVATION_CONFIG"]
    assert rows[3]["args"][2] == str(run_dir / "tasks/floor_2")
    assert rows[4]["args"][2:5] == [str(run_dir / "tasks/floor_2"), "--observations", str(run_dir / "observations/floor_2")]
    assert rows[4]["args"][rows[4]["args"].index("--language") + 1] == "en"
    assert rows[5]["args"][2:5] == [str(run_dir / folder / "floor_2") for folder in ("tasks", "observations", "instructions")]
    assert rows[6]["args"] == ["scripts/export_navigation_dataset.py", "--verify", str(run_dir / "vln_dataset")]


@pytest.mark.parametrize("stage,count", [("run.py", 1), ("sample_navigation.py", 3), ("generate_navigation_instructions.py", 5)])
def test_demo_stops_after_stage_failure(demo, stage, count):
    demo["DEMO_FAIL_STAGE"] = stage
    result = subprocess.run(["bash", str(SCRIPT)], env=demo, capture_output=True, text=True)
    assert result.returncode == 7
    assert len(calls(demo)) == count
    assert "已有产物" in result.stderr


def test_demo_stops_before_rendering_when_sampling_is_empty(demo):
    demo["DEMO_EMPTY"] = "1"
    result = subprocess.run(["bash", str(SCRIPT)], env=demo, capture_output=True, text=True)
    assert result.returncode == 1
    assert len(calls(demo)) == 3
    assert "sampling_report.json" in result.stderr


@pytest.mark.parametrize("key,value", [("FLOOR", "3"), ("FLOOR", "0"), ("RUN_NAME", "../existing"),
                                      ("LANGUAGE", "fr"), ("ISAAC_SIM", "/missing")])
def test_demo_rejects_invalid_options_before_generation(demo, key, value):
    demo[key] = value
    result = subprocess.run(["bash", str(SCRIPT)], env=demo, capture_output=True, text=True)
    assert result.returncode != 0
    assert not calls(demo)


def test_demo_refuses_to_reuse_existing_run_directory(demo):
    scene = json.loads(Path(demo["SCENE_CONFIG"]).read_text())
    run_dir = Path(scene["building"]["output_dir"]) / demo["RUN_NAME"]
    run_dir.mkdir(parents=True)
    marker = run_dir / "keep.txt"
    marker.write_text("existing scene")
    result = subprocess.run(["bash", str(SCRIPT)], env=demo, capture_output=True, text=True)
    assert result.returncode != 0
    assert not calls(demo)
    assert marker.read_text() == "existing scene"
