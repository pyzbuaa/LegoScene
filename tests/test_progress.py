import json
from threading import Barrier, Event, enumerate as running_threads
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from legoscene import llm, progress
from legoscene.pipeline import graph
from legoscene.pipeline.state import make_config
from legoscene.planning.topology import TopologyBubblePlanner


@pytest.fixture
def client(tmp_path):
    path = tmp_path / "llm.json"
    path.write_text(json.dumps({
        "base_url": "https://example.com/v1", "model": "test-model", "api_key": "private-test-key",
    }))
    return llm.OpenAIWrapper(path)


def set_response(client, create):
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def response(text="{}"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_dag_only_shows_requested_stages(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PORTABLE_OUTLINE_POOL_DIR", raising=False)
    graph.run_pipeline(make_config("office", output_dir=str(tmp_path), portable_outline_seed=42), until="outline")
    output = capsys.readouterr().out
    assert "[执行 DAG]\n  初始化运行资源\n  ↓\n  统一环境参数\n  ↓\n  运行初始化\n  ↓\n  建筑外轮廓" in output
    assert "[开始] 流水线 > 建筑外轮廓" in output
    assert "[完成] 流水线 | 耗时" in output
    assert "LLM 请求" not in output
    assert "各层房间几何与户型汇总" not in output


@pytest.mark.parametrize("error", [ValueError("bad input"), KeyboardInterrupt()])
def test_failed_step_stops_heartbeat_and_restores_context(monkeypatch, capsys, error):
    seen = Event()
    emit = progress._emit
    def capture(text):
        emit(text)
        if "[进行中]" in text:
            seen.set()
    monkeypatch.setattr(progress, "_emit", capture)
    monkeypatch.setattr(progress, "HEARTBEAT_SECONDS", 0.01)
    with pytest.raises(type(error)) as caught:
        with progress.step("失败阶段", heartbeat=True):
            assert seen.wait(2), "heartbeat was not emitted"
            raise error
    assert caught.value is error
    assert not any(thread.name == "legoscene-progress" for thread in running_threads())
    progress.message("后续操作")
    output = capsys.readouterr().out
    assert "[失败] 失败阶段 | 耗时" in output
    assert "[完成] 失败阶段" not in output
    assert "失败阶段" not in output.splitlines()[-1]


def test_slow_llm_shows_context_and_heartbeat(client, monkeypatch, capsys):
    seen = Event()
    emit = progress._emit
    def capture(text):
        emit(text)
        if "[进行中]" in text:
            seen.set()
    monkeypatch.setattr(progress, "_emit", capture)
    monkeypatch.setattr(progress, "HEARTBEAT_SECONDS", 0.01)
    def create(**kwargs):
        assert seen.wait(2), "no progress while waiting for model"
        return response()
    set_response(client, create)
    with progress.step("建筑功能规划"):
        assert client.chat([{"role": "user", "content": "private prompt"}]) == "{}"
    output = capsys.readouterr().out
    assert "[进行中] 建筑功能规划 > LLM 请求（test-model） | 已耗时" in output
    assert "[完成] 建筑功能规划 > LLM 请求（test-model） | 耗时" in output
    assert "LLM 响应已返回，2 字符" in output
    assert "private prompt" not in output and "private-test-key" not in output


def test_llm_failure_is_reported_without_changing_exception(client, capsys):
    error = TimeoutError("request timed out")
    def create(**kwargs):
        raise error
    set_response(client, create)
    with pytest.raises(TimeoutError) as caught:
        with progress.step("种子规划"):
            client.chat([])
    assert caught.value is error
    output = capsys.readouterr().out
    assert "[失败] 种子规划 > LLM 请求（test-model） | 耗时" in output
    assert "TimeoutError: request timed out" in output
    assert "LLM 响应已返回" not in output
    assert "[完成]" not in output


def test_llm_compatibility_retry_is_visible(client, capsys):
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise BadRequestError(
                "Use max_completion_tokens instead of max_tokens; temperature unsupported",
                response=httpx.Response(400, request=httpx.Request("POST", "https://example.com/v1")),
                body=None,
            )
        return response()
    set_response(client, create)
    assert client.chat([]) == "{}"
    assert len(calls) == 2
    assert "max_tokens" in calls[0]
    assert "max_tokens" not in calls[1] and "temperature" not in calls[1]
    assert calls[1]["max_completion_tokens"] == 20000
    output = capsys.readouterr().out
    assert "参数兼容重试" in output
    assert output.count("[开始]") == output.count("[完成]") == 1


def test_concurrent_topology_logs_keep_stage_and_floor(client, tmp_path, capsys, monkeypatch):
    topo = {"nodes": [{"id": "hub", "type": "main", "area": 100}], "edges": []}
    (tmp_path / "program.json").write_text(json.dumps({"floors": [
        {"index": 1, "rooms": [{"id": "hub"}]}, {"index": 2, "rooms": [{"id": "hub"}]},
    ]}))
    (tmp_path / "layout.json").write_text(json.dumps({"nodes": {"main": {
        "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]], "area": 100,
    }}}))
    barrier = Barrier(2)
    def create(**kwargs):
        barrier.wait(timeout=2)
        return response(json.dumps(topo))
    set_response(client, create)
    planner = TopologyBubblePlanner(str(tmp_path), workers=2, llm=client)
    monkeypatch.setattr(planner, "draw_bubble_graph", lambda *args: None)
    with progress.step("各层拓扑规划"):
        result = planner.plan_from_program(str(tmp_path / "program.json"), str(tmp_path / "layout.json"))
    assert set(result) == {1, 2}
    output = capsys.readouterr().out
    for floor in (1, 2):
        assert f"[开始] 各层拓扑规划 > 第 {floor} 层拓扑规划 > LLM 请求（test-model）" in output
        assert f"[完成] 各层拓扑规划 > 第 {floor} 层拓扑规划 > LLM 请求（test-model）" in output
    assert not any("第 1 层" in line and "第 2 层" in line for line in output.splitlines())


def test_pipeline_failure_reports_stage_and_preserves_exception(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PORTABLE_OUTLINE_POOL_DIR", raising=False)
    error = RuntimeError("planning failed")
    def fail(state):
        raise error
    monkeypatch.setattr(graph.nodes, "portable_program_and_cores", fail)
    monkeypatch.setattr(graph.nodes, "OpenAIWrapper", lambda path: object())
    with pytest.raises(RuntimeError) as caught:
        graph.run_pipeline(make_config("office", output_dir=str(tmp_path)), until="program")
    assert caught.value is error
    output = capsys.readouterr().out
    assert "[失败] 流水线 > 建筑规划" in output
    assert "[失败] 流水线 | 耗时" in output
    assert "[完成] 流水线 > 建筑规划" not in output
