import sys
from types import SimpleNamespace

import pytest

from legoscene.scene import pipeline as scene_pipeline
from scripts import run


@pytest.mark.parametrize("llm_config", [None, "config/llm.qwen-8b.json"])
@pytest.mark.parametrize("resume", [False, True])
def test_run_cli_passes_selected_model_config(tmp_path, monkeypatch, llm_config, resume):
    arguments = ["run.py"]
    if llm_config is not None:
        arguments += ["--llm-config", llm_config]
    if resume:
        scene_config = tmp_path / "scene.json"
        scene_config.write_text("{}")
        arguments += ["--scene-config", str(scene_config), "--resume", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", arguments)
    calls = []

    def generate(config, **kwargs):
        calls.append(("generate", config))
        return SimpleNamespace(portable={})

    def restore(config, run_dir, **kwargs):
        calls.append(("resume", config))
        assert run_dir == str(tmp_path)
        return SimpleNamespace(portable={})

    monkeypatch.setattr(run, "run_pipeline", generate)
    monkeypatch.setattr(scene_pipeline, "resume_scene", restore)
    run.main()
    assert len(calls) == 1
    mode, config = calls[0]
    assert mode == ("resume" if resume else "generate")
    assert config.llm_config_path == (llm_config or "config/llm.json")
    assert config.log_level == "INFO"


def test_cli_debug_option_reaches_pipeline(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--log-level", "debug"])
    def generate(config, **kwargs):
        assert config.log_level == "DEBUG"
        return SimpleNamespace(portable={})
    monkeypatch.setattr(run, "run_pipeline", generate)
    assert run.main() == 0


def test_cli_failure_is_nonzero_with_traceback_in_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    def fail(config, **kwargs):
        raise ValueError("invalid floor geometry")
    monkeypatch.setattr(run, "run_pipeline", fail)
    assert run.main() == 1
    output = capsys.readouterr().out
    assert "invalid floor geometry" in output and "Traceback" not in output
    errors = next((tmp_path / "llm_planning_output").glob("failed_*/error.log")).read_text()
    assert "Traceback" in errors and "ValueError: invalid floor geometry" in errors
