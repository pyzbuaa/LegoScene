import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Barrier, Event, enumerate as running_threads
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from legoscene import llm, progress
from legoscene.pipeline import graph
from legoscene.pipeline.state import make_config
from legoscene.pipeline.stages import stage_plan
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
    assert "执行阶段" in output and "┌" in output and "└" in output
    assert "1. 建筑规划" in output and "轮廓" in output
    assert "[建筑规划/轮廓] 开始" in output
    assert "户型规划" not in output
    assert "[流水线] 完成" in output
    assert "初始化运行资源" not in output
    assert "LLM 请求" not in output
    assert "各层房间几何与户型汇总" not in output


@pytest.mark.parametrize("error", [ValueError("bad input"), KeyboardInterrupt()])
def test_failed_step_stops_heartbeat_and_restores_context(monkeypatch, capsys, error):
    seen = Event()
    emit = progress._emit
    def capture(text):
        emit(text)
        if "......" in text:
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
    assert "ERROR [失败阶段] 失败" in output
    assert "[失败阶段] 完成" not in output
    assert "失败阶段" not in output.splitlines()[-1]


def test_slow_llm_shows_context_and_heartbeat(client, monkeypatch, capsys):
    seen = Event()
    emit = progress._emit
    def capture(text):
        emit(text)
        if "......" in text:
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
    assert "...... [建筑功能规划] 等待模型响应" in output
    assert "[建筑功能规划] 完成" in output
    assert "LLM 响应已返回" not in output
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
    assert "ERROR [种子规划] 失败" in output
    assert output.count("TimeoutError: request timed out") == 1
    assert "LLM 响应已返回" not in output
    assert "[种子规划] 完成" not in output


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
    assert "LLM 响应已返回" not in output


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
        assert f"[户型规划/拓扑][F{floor}] 开始" in output
        assert f"[户型规划/拓扑][F{floor}] 完成" in output
    assert not any("[F1]" in line and "[F2]" in line for line in output.splitlines())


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
    assert "ERROR [建筑规划" in output
    assert output.count("RuntimeError: planning failed") == 1
    assert "[流水线] 完成" not in output
    error_log = next(tmp_path.glob("office_*/error.log")).read_text()
    assert "Traceback" in error_log and "RuntimeError: planning failed" in error_log


def test_verbose_details_are_saved_without_redirecting_other_stdout(tmp_path, capsys):
    detail = "full diagnostic " * 100
    with progress.log_run(directory=tmp_path):
        with progress.step("资产选型", floor=2, room="meeting") as task:
            progress.debug_print(detail)
            progress.message("选型完成")
            task.result("选中 3 件")
        print("unrelated stdout")
    output = capsys.readouterr().out
    assert "full diagnostic" not in output
    assert "[资产选型][F2][meeting]" in output and "选中 3 件" in output
    assert "unrelated stdout" in output
    saved = (tmp_path / "run.log").read_text()
    assert detail.strip() in saved and "[资产选型][F2][meeting]" in saved
    assert not (tmp_path / "error.log").read_text()


@pytest.mark.parametrize("level,visible", [("INFO", False), ("DEBUG", True)])
def test_debug_level_changes_terminal_only(tmp_path, capsys, level, visible):
    with progress.log_run(level, directory=tmp_path):
        progress.debug_print("solver details")
    assert ("solver details" in capsys.readouterr().out) == visible
    assert "solver details" in (tmp_path / "run.log").read_text()


def test_one_heartbeat_summarizes_concurrent_rooms_and_nested_operations(tmp_path, monkeypatch, capsys):
    ready, release, seen = Barrier(3), Event(), Event()
    emit = progress._emit
    def capture(text):
        emit(text)
        if "......" in text and "[F1][room1]" in text and "[F2][room2]" in text:
            seen.set()
    monkeypatch.setattr(progress, "_emit", capture)
    monkeypatch.setattr(progress, "HEARTBEAT_SECONDS", .01)
    def worker(floor):
        with progress.step("房间摆放", floor=floor, room=f"room{floor}", heartbeat=True,
                           stage="家具摆放", substage="布局求解"):
            with progress.step("检索", heartbeat=True, level="DEBUG"):
                ready.wait(timeout=2)
                assert release.wait(2)
    with progress.log_run(directory=tmp_path):
        with progress.step("流水线", heartbeat=True):
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(copy_context().run, worker, floor) for floor in (1, 2)]
                try:
                    ready.wait(timeout=2)
                    assert seen.wait(2)
                    assert sum(t.name == "legoscene-progress" for t in running_threads()) == 1
                finally:
                    release.set()
                for future in futures:
                    future.result()
    assert not any(t.name == "legoscene-progress" for t in running_threads())
    status = [line for line in capsys.readouterr().out.splitlines() if "......" in line]
    assert status and all("[流水线]" not in line for line in status)
    assert all("[家具摆放/布局求解]" in line and "[检索]" not in line for line in status)


def test_llm_request_is_archived_before_network_and_response_before_parsing(client, tmp_path, capsys):
    raw = "invalid JSON response"
    def create(**kwargs):
        request = json.loads((tmp_path / "logs/llm/00001.request.json").read_text())
        assert request["request"]["messages"][0]["content"] == "full prompt"
        assert request["context"]["floor"] == 2
        assert request["context"]["room"] == "office"
        assert not (tmp_path / "logs/llm/00001.response.txt").exists()
        return response(raw)
    set_response(client, create)
    with progress.log_run(directory=tmp_path):
        with progress.step("房间选型", floor=2, room="office"):
            assert client.chat([{"role": "user", "content": "full prompt"}]) == raw
            with pytest.raises(json.JSONDecodeError):
                json.loads(raw)
    assert (tmp_path / "logs/llm/00001.response.txt").read_text() == raw
    assert "full prompt" not in capsys.readouterr().out
    assert "private-test-key" not in (tmp_path / "logs/llm/00001.request.json").read_text()


def test_llm_network_failure_keeps_request_and_one_full_traceback(client, tmp_path, capsys):
    failure = TimeoutError("network timed out")
    def create(**kwargs):
        raise failure
    set_response(client, create)
    with pytest.raises(TimeoutError):
        with progress.log_run(directory=tmp_path):
            with progress.step("外层"):
                client.chat([{"role": "user", "content": "failed request"}])
    assert (tmp_path / "logs/llm/00001.request.json").is_file()
    assert not (tmp_path / "logs/llm/00001.response.txt").exists()
    errors = (tmp_path / "error.log").read_text()
    assert errors.count("Traceback") == 1
    assert "TimeoutError: network timed out" in errors
    assert capsys.readouterr().out.count("TimeoutError: network timed out") == 1


def test_resumed_run_does_not_overwrite_model_archives(client, tmp_path):
    set_response(client, lambda **kwargs: response("first response"))
    with progress.log_run(directory=tmp_path):
        client.chat([{"role": "user", "content": "first prompt"}])
    original = (tmp_path / "logs/llm/00001.request.json").read_bytes()
    set_response(client, lambda **kwargs: response("second response"))
    with progress.log_run(directory=tmp_path):
        client.chat([{"role": "user", "content": "second prompt"}])
    assert (tmp_path / "logs/llm/00001.request.json").read_bytes() == original
    assert (tmp_path / "logs/llm/00001.response.txt").read_text() == "first response"
    assert (tmp_path / "logs/llm/00002.response.txt").read_text() == "second response"


def test_legacy_warning_is_visible_and_repetitions_are_collapsed(tmp_path, capsys):
    with progress.log_run(directory=tmp_path):
        with progress.scope(floor=1, room="office"):
            for _ in range(3):
                progress.debug_print("[walkable-debug] All solutions failed reachability check. Using rank-0 fallback.")
    output = capsys.readouterr().out
    assert output.count("候选布局均未通过连通检查") == 1
    assert "合并重复警告 2 条" in output
    assert "[F1][office]" in output
    assert (tmp_path / "run.log").read_text().count("All solutions failed") == 3


def test_explicit_stage_hierarchy_survives_nested_helpers_and_model_requests(client, tmp_path, capsys):
    set_response(client, lambda **kwargs: response())
    with progress.log_run(directory=tmp_path):
        with progress.step("合并楼层处理", level="DEBUG", stage="楼层处理"):
            with progress.step("房间审核", stage="资产选型", substage="审核", floor=1, room="restrooms"):
                with progress.step("内部候选比较", level="DEBUG"):
                    progress.message("审核候选")
                    client.chat([])
            progress.message("返回父阶段")
    output = capsys.readouterr().out
    assert "[资产选型/审核][F1][restrooms] 审核候选" in output
    assert "[资产选型/审核][F1][restrooms] 完成" in output
    assert "[楼层处理] 返回父阶段" in output
    assert "[房间审核]" not in output and "[内部候选比较]" not in output and "/LLM" not in output
    request = json.loads((tmp_path / "logs/llm/00001.request.json").read_text())
    assert request["context"]["stage"] == "资产选型"
    assert request["context"]["substage"] == "审核"
    assert "内部候选比较" in request["context"]["stages"]


def test_stage_overview_is_one_standalone_aligned_box(tmp_path, monkeypatch, capsys):
    emitted = []
    emit = progress._emit
    def capture(text):
        emitted.append(text)
        emit(text)
    monkeypatch.setattr(progress, "_emit", capture)
    monkeypatch.setenv("COLUMNS", "48")
    with progress.log_run(directory=tmp_path):
        progress.show_pipeline(stage_plan("usd"))
        progress.message("继续运行")
    boxes = [text for text in emitted if text.startswith("\n┌")]
    assert len(boxes) == 1 and boxes[0].endswith("┘\n")
    rows = boxes[0].strip().splitlines()
    # Chinese characters occupy two terminal cells; borders and arrows occupy one.
    widths = [len(row) + sum("\u4e00" <= char <= "\u9fff" for char in row) for row in rows]
    assert len(set(widths)) == 1
    assert "执行阶段" in boxes[0] and "审核" in boxes[0] and "布局求解" in boxes[0]
    assert "继续运行" not in boxes[0]
    assert boxes[0].strip() in (tmp_path / "run.log").read_text()
    output = capsys.readouterr().out
    assert output.index("┘") < output.index("继续运行")


@pytest.mark.parametrize("until,options,names", [
    ("outline", {}, ["建筑规划"]),
    ("topology", {}, ["建筑规划", "户型规划"]),
    ("structure", {}, ["建筑规划", "户型规划", "结构生成"]),
    ("objects", {}, ["建筑规划", "户型规划", "结构生成", "资产选型"]),
    ("usd", {"empty_building": True}, ["建筑规划", "户型规划", "结构生成", "楼梯生成", "USD 导出"]),
    ("usd", {"resume": True}, ["结构生成", "资产选型", "家具摆放", "楼梯生成", "USD 导出"]),
])
def test_stage_overview_matches_selected_work(until, options, names):
    assert [name for name, _ in stage_plan(until, **options)] == names
