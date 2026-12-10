"""Compact terminal progress and complete, per-run diagnostic logs."""

from __future__ import annotations

import builtins
import json
import logging
import re
import shutil
import traceback
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from threading import Event, RLock, Thread
from time import monotonic


HEARTBEAT_SECONDS = 10
LEVELS = {name: getattr(logging, name) for name in ("DEBUG", "INFO", "WARNING", "ERROR")}
_path = ContextVar("legoscene_progress", default=())
_floor = ContextVar("legoscene_floor", default=None)
_room = ContextVar("legoscene_room", default=None)
_stage = ContextVar("legoscene_stage", default=None)
_substage = ContextVar("legoscene_substage", default=None)
_session = ContextVar("legoscene_log_session", default=None)
_print_lock = RLock()


def _emit(text: str) -> None:
    with _print_lock:
        builtins.print(text, flush=True)


def _context():
    return _path.get(), _floor.get(), _room.get(), _stage.get(), _substage.get()


def _prefix(context, *, full=False):
    path, floor, room = context[:3]
    label = " > ".join(path) if full else (path[-1] if path else "运行")
    if not full and len(context) == 5 and context[3] is not None:
        label = "/".join(value for value in context[3:] if value)
    elif not full and label.startswith("LLM 请求") and len(path) > 1:
        label = path[-2]
    prefix = label if label == "......" else f"[{label}]"
    return prefix + "".join(f"[{value}]" for value in (f"F{floor}" if floor is not None else None, room)
                   if value is not None)


class RunLog:
    def __init__(self, level="INFO", fallback_dir=None):
        self.threshold = LEVELS[level.upper()]
        self.fallback_dir = Path(fallback_dir) if fallback_dir else None
        self.directory = None
        self.streams = []
        self.pending = []
        self.active = {}
        self.seen_errors = {}
        self.failures = []
        self.warning_count = 0
        self.repeated_warnings = 0
        self.warned = set()
        self.requests = 0
        self.lock = RLock()
        self.stop = Event()
        self.monitor = None

    def attach(self, directory):
        with self.lock:
            directory = Path(directory).resolve()
            if self.directory == directory:
                return
            if self.directory is not None:
                raise ValueError("A log session cannot switch run directories")
            directory.mkdir(parents=True, exist_ok=True)
            self.directory = directory
            self.streams = [(logging.DEBUG, (directory / "run.log").open("a", encoding="utf-8")),
                            (logging.ERROR, (directory / "error.log").open("a", encoding="utf-8"))]
            for level, text in self.pending:
                self._write_files(level, text)
            self.pending.clear()
        message(f"日志：{directory / 'run.log'}")

    def _write_files(self, level, text):
        if not self.streams:
            self.pending.append((level, text))
        for minimum, stream in self.streams:
            if level >= minimum:
                stream.write(text + "\n")
                stream.flush()

    def write(self, level, text, context, exception=None):
        now = datetime.now().strftime("%H:%M:%S")
        name = logging.getLevelName(level)
        with self.lock:
            if level == logging.WARNING:
                key = (context, text)
                if key in self.warned:
                    self.repeated_warnings += 1
                    level, name = logging.DEBUG, "DEBUG"
                else:
                    self.warned.add(key)
                    self.warning_count += 1
            if exception is not None:
                if id(exception) in self.seen_errors:
                    level, name = logging.DEBUG, "DEBUG"
                else:
                    self.seen_errors[id(exception)] = exception
                    self.failures.append((_prefix(context), str(exception)))
            record = f"{now} {name:5} {_prefix(context, full=True)} {text}"
            if exception is not None:
                record += "\n" + "".join(traceback.format_exception(exception)).rstrip()
            self._write_files(level, record)
            if level >= self.threshold:
                if self.threshold == logging.DEBUG:
                    _emit(record)
                    return
                compact = " ".join(str(text).split())
                if len(compact) > 240:
                    compact = compact[:237] + "…"
                _emit(f"{now} {name:5} {_prefix(context)} {compact}")

    def start_monitor(self):
        with self.lock:
            if self.monitor is None:
                self.monitor = Thread(target=self._monitor, name="legoscene-progress", daemon=True)
                self.monitor.start()

    def _monitor(self):
        while not self.stop.wait(HEARTBEAT_SECONDS):
            with self.lock:
                tasks = list(self.active.values())
            tasks = [task for task in tasks if task.heartbeat and not any(
                other is not task
                and (task.context[1] is None or other.context[1] == task.context[1])
                and (task.context[2] is None or other.context[2] == task.context[2])
                and len(other.context[0]) > len(task.context[0])
                and other.context[0][:len(task.context[0])] == task.context[0]
                for other in tasks if other.heartbeat)]
            if not tasks:
                continue
            detail = "；".join(f"{_prefix(task.context)} {task.detail or '进行中'}，"
                              f"{monotonic() - task.started:.0f}s" for task in tasks)
            self.write(logging.INFO, detail, (("......",), None, None))

    def close(self, exception=None):
        self.stop.set()
        if self.monitor:
            self.monitor.join()
        if exception is not None:
            self.write(logging.ERROR, f"运行失败：{type(exception).__name__}: {exception}", _context(), exception)
        if self.failures and self.directory is None and self.fallback_dir:
            self.attach(self.fallback_dir / ("failed_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
        if self.warning_count or self.failures:
            self.write(logging.INFO, f"运行汇总：警告 {self.warning_count} 条，失败 {len(self.failures)} 项"
                       + (f"，合并重复警告 {self.repeated_warnings} 条" if self.repeated_warnings else "")
                       + (f"；详情：{self.directory / 'run.log'}" if self.directory else ""),
                       (("汇总",), None, None))
        if self.failures and self.directory:
            self.write(logging.ERROR, f"错误详情：{self.directory / 'error.log'}", (("汇总",), None, None))
        for _, stream in self.streams:
            stream.close()


@contextmanager
def log_run(level="INFO", *, directory=None, fallback_dir=None):
    """Share one thread-safe sink and one heartbeat across a pipeline invocation."""
    if _session.get() is not None:
        yield _session.get()
        return
    session = RunLog(level, fallback_dir)
    token = _session.set(session)
    error = None
    try:
        if directory is not None:
            session.attach(directory)
        yield session
    except BaseException as exc:
        error = exc
        raise
    finally:
        session.close(error)
        _session.reset(token)


def logged_run(action):
    """Also enable run logs for callers using the Python pipeline API."""
    @wraps(action)
    def run(config, *args, **kwargs):
        with log_run(config.log_level, fallback_dir=config.portable_output_dir):
            return action(config, *args, **kwargs)
    return run


def attach_run_directory(directory):
    if _session.get() is not None:
        _session.get().attach(directory)


def message(text, *, level="INFO", exception=None, floor=None, room=None, stage=None, substage=None):
    numeric = LEVELS[level.upper()]
    path, current_floor, current_room, current_stage, current_substage = _context()
    context = (path, current_floor if floor is None else floor, current_room if room is None else room,
               current_stage if stage is None else stage,
               substage if substage is not None or stage is not None else current_substage)
    session = _session.get()
    if session is not None:
        session.write(numeric, str(text), context, exception)
    elif numeric >= logging.INFO:
        _emit(f"{datetime.now():%H:%M:%S} {level.upper():5} {_prefix(context)} {' '.join(str(text).split())}")


def warning(text):
    message(text, level="WARNING")


def debug_print(*values, sep=" ", end="\n", file=None, flush=False):
    """Route legacy prints without redirecting stdout; surface explicit warnings."""
    text = sep.join(map(str, values)) + end
    if text.strip():
        head = text.strip()
        important = re.match(r"(?:\[[^\]\n]+\]\s*)?(?:\[?(?:WARN(?:ING)?|ERROR)\]?|Warning:|Error:|⚠️|❌)",
                             head, re.IGNORECASE)
        if head.startswith("[walkable-debug] All solutions failed"):
            warning("候选布局均未通过连通检查，使用首选方案；详见 run.log")
            message(text.rstrip(), level="DEBUG")
        else:
            message(text.rstrip(), level="WARNING" if important else "DEBUG")


@contextmanager
def scope(*, floor=None, room=None, stage=None, substage=None):
    tokens = [(_floor, _floor.set(floor))] if floor is not None else []
    if room is not None:
        tokens.append((_room, _room.set(room)))
    if stage is not None:
        tokens += [(_stage, _stage.set(stage)), (_substage, _substage.set(substage))]
    elif substage is not None:
        tokens.append((_substage, _substage.set(substage)))
    try:
        yield
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


@dataclass
class Task:
    context: tuple
    started: float
    heartbeat: bool
    detail: str = ""
    summary: str = ""

    def update(self, detail):
        self.detail = detail

    def result(self, summary):
        self.summary = summary


@contextmanager
def step(label, *, heartbeat=False, level="INFO", floor=None, room=None, stage=None, substage=None):
    if _session.get() is None:
        with log_run():
            with step(label, heartbeat=heartbeat, level=level, floor=floor, room=room,
                      stage=stage, substage=substage) as task:
                yield task
        return
    if stage is None and _stage.get() is None and label != "流水线" and level != "DEBUG":
        stage = label
    with scope(floor=floor, room=room, stage=stage, substage=substage):
        token = _path.set(_path.get() + (label,))
        task = Task(_context(), monotonic(), heartbeat)
        session = _session.get()
        message("开始", level=level)
        if session is not None:
            with session.lock:
                session.active[id(task)] = task
            if heartbeat:
                session.start_monitor()
        error = None
        try:
            yield task
        except BaseException as exc:
            error = exc
            message(f"失败，{monotonic() - task.started:.1f}s：{type(exc).__name__}: {exc}",
                    level="ERROR", exception=exc)
            raise
        finally:
            if session is not None:
                with session.lock:
                    session.active.pop(id(task), None)
            if error is None:
                message(f"完成，{monotonic() - task.started:.1f}s"
                        + (f"；{task.summary}" if task.summary else ""), level=level)
            _path.reset(token)


def _display_width(text):
    return sum(0 if unicodedata.combining(char) else
               2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1 for char in text)


def show_pipeline(stages):
    """Print the complete overview as one block, with CJK-aware border alignment."""
    rows = ["执行阶段"]
    limit = max(24, min(72, shutil.get_terminal_size((88, 24)).columns - 4))
    for index, entry in enumerate(stages, 1):
        stage, children = (entry, []) if isinstance(entry, str) else entry
        rows.append(f"{index}. {stage}")
        line = "   "
        for child in children:
            part = (" → " if line.strip() else "") + child
            if _display_width(line + part) > limit and line.strip():
                rows.append(line)
                line = "   " + child
            else:
                line += part
        if line.strip():
            rows.append(line)
    width = max(map(_display_width, rows))
    border = "─" * (width + 2)
    lines = ["┌" + border + "┐"]
    for index, row in enumerate(rows):
        lines.append("│ " + row + " " * (width - _display_width(row)) + " │")
        if index == 0:
            lines.append("├" + border + "┤")
    lines.append("└" + border + "┘")
    block = "\n".join(lines)
    session = _session.get()
    if session is not None:
        with session.lock:
            session._write_files(logging.INFO, block)
            if session.threshold <= logging.INFO:
                _emit("\n" + block + "\n")
    else:
        _emit("\n" + block + "\n")


def archive_llm_request(params):
    """Persist model inputs before network I/O; credentials are not in params."""
    session = _session.get()
    if session is None or session.directory is None:
        return None
    with session.lock:
        session.requests += 1
        folder = session.directory / "logs" / "llm"
        folder.mkdir(parents=True, exist_ok=True)
        payload = {"context": {"stages": list(_path.get()), "stage": _stage.get(), "substage": _substage.get(),
                               "floor": _floor.get(), "room": _room.get()},
                   "request": params}
        while True:
            prefix = folder / f"{session.requests:05d}"
            try:
                with prefix.with_suffix(".request.json").open("x", encoding="utf-8") as stream:
                    json.dump(payload, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
                return prefix
            except FileExistsError:
                session.requests += 1
