"""
Background tasks for the GUI.

Network calls must never run on the GUI thread (the window would freeze). `TaskRunner.run()` executes a plain
Python function on a worker thread and delivers its result or exception back on the GUI thread.

    runner.run(lambda: client.summary(), on_result=render, on_error=show, key="summary")

* `key` marks a task as "the latest of its kind": if a newer task with the same key is started, results of
  older ones are silently dropped, so a slow old response can never overwrite a newer one.
* Exceptions are never lost: they arrive in on_error(exc, traceback_text), or are logged if there is no handler.
* Callbacks always run on the GUI thread, so they may touch widgets freely.
* `shutdown()` stops delivering results and waits for running tasks; call it when the window closes.
"""
from __future__ import annotations

import itertools
import logging
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

log = logging.getLogger("routecache.dashboard.tasks")


class _Signals(QObject):
    done = Signal(int, object, object, str)          # task id, result, exception, traceback text


class _Task(QRunnable):
    def __init__(self, task_id: int, fn: Callable[[], Any], signals: _Signals):
        super().__init__()
        self.task_id, self.fn, self.signals = task_id, fn, signals
        self.setAutoDelete(False)                    # TaskRunner owns the lifetime (see _on_done)

    def run(self) -> None:
        try:
            result = self.fn()
        except BaseException as e:                   # noqa: BLE001 - reported, never swallowed
            self.signals.done.emit(self.task_id, None, e, traceback.format_exc())
        else:
            self.signals.done.emit(self.task_id, result, None, "")


class TaskRunner(QObject):
    def __init__(self, parent: QObject | None = None, max_threads: int = 6):
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max_threads)
        self._signals = _Signals(self)
        self._signals.done.connect(self._on_done)
        self._ids = itertools.count(1)
        self._tasks: dict[int, tuple[_Task, Callable | None, Callable | None, str | None]] = {}
        self._latest: dict[str, int] = {}
        self._closing = False

    def run(self, fn: Callable[[], Any], on_result: Callable[[Any], None] | None = None,
            on_error: Callable[[BaseException, str], None] | None = None, key: str | None = None) -> int:
        if self._closing:
            return 0
        task_id = next(self._ids)
        task = _Task(task_id, fn, self._signals)
        self._tasks[task_id] = (task, on_result, on_error, key)
        if key:
            self._latest[key] = task_id
        self._pool.start(task)
        return task_id

    @property
    def pending(self) -> int:
        return len(self._tasks)

    def _on_done(self, task_id: int, result: Any, exc: BaseException | None, tb: str) -> None:
        entry = self._tasks.pop(task_id, None)
        if entry is None or self._closing:
            return
        _, on_result, on_error, key = entry
        if key and self._latest.get(key) != task_id:
            return                                    # superseded by a newer task with the same key
        try:
            if exc is not None:
                if on_error:
                    on_error(exc, tb)
                else:
                    log.error("Background task failed:\n%s", tb)
            elif on_result:
                on_result(result)
        except Exception:                             # a bad callback must not kill the event loop
            log.exception("Error in task callback")

    def shutdown(self, timeout_ms: int = 3000) -> None:
        self._closing = True
        self._pool.waitForDone(timeout_ms)