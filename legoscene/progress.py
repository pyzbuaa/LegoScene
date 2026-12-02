"""Plain terminal progress with nested labels and long-operation heartbeats."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from threading import Event, Lock, Thread
from time import monotonic


HEARTBEAT_SECONDS = 10
_path = ContextVar("legoscene_progress", default=())
_print_lock = Lock()


def _emit(text: str) -> None:
    with _print_lock:
        print(text, flush=True)


def message(text: str) -> None:
    path = " > ".join(_path.get())
    _emit(f"{datetime.now():%H:%M:%S} [进度] {path + ' | ' if path else ''}{text}")


def show_pipeline(labels: list[str]) -> None:
    _emit("[执行 DAG]\n  " + "\n  ↓\n  ".join(labels))


@contextmanager
def step(label: str, *, heartbeat: bool = False):
    path = _path.get() + (label,)
    token = _path.set(path)
    description = " > ".join(path)
    started = monotonic()
    stopped = Event()
    error = None
    _emit(f"{datetime.now():%H:%M:%S} [开始] {description}")

    def report_wait():
        while not stopped.wait(HEARTBEAT_SECONDS):
            _emit(f"{datetime.now():%H:%M:%S} [进行中] {description} | 已耗时 {monotonic() - started:.1f}s")

    thread = Thread(target=report_wait, name="legoscene-progress", daemon=True) if heartbeat else None
    if thread:
        thread.start()
    try:
        yield
    except BaseException as exc:
        error = exc
        raise
    finally:
        stopped.set()
        if thread:
            thread.join()
        elapsed = monotonic() - started
        status = "失败" if error else "完成"
        detail = f" | {type(error).__name__}: {error}" if error else ""
        _path.reset(token)
        _emit(f"{datetime.now():%H:%M:%S} [{status}] {description} | 耗时 {elapsed:.1f}s{detail}")
