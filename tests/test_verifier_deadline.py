"""Deadline regressions without model downloads, subprocesses or sleeps."""

import threading
from types import SimpleNamespace

import pytest

from app.errors import VerifierUnavailableError
from app.verifier import cross_encoder as ce


def verifier():
    v = object.__new__(ce.CrossEncoderVerifier)
    v.timeout_seconds = 10.0
    v._lock = threading.Lock()
    v._process = SimpleNamespace(is_alive=lambda: True)
    v._request_id = 0
    return v


def test_busy_lock_times_out_without_stopping_another_callers_worker():
    v = verifier()
    budgets = []

    class BusyLock:
        def acquire(self, *, timeout):
            budgets.append(timeout)
            return False

        def __enter__(self):
            pytest.fail("Lock acquisition must be bounded")

        def release(self):
            pytest.fail("A lock we did not acquire must not be released")

    v._lock = BusyLock()
    v._stop_worker = lambda: pytest.fail("Do not stop another caller's worker")
    with pytest.raises(VerifierUnavailableError, match="waiting"):
        v._predict_with_timeout("a", "b")
    assert budgets == [10.0]


def test_lock_and_queue_waits_share_one_deadline(monkeypatch):
    v = verifier()
    clock, budgets = [0.0], []
    monkeypatch.setattr(ce, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Lock:
        released = False

        def acquire(self, *, timeout):
            budgets.append(timeout)
            clock[0] += 4.0
            return True

        def release(self):
            self.released = True

    def put(item, *, timeout):
        budgets.append(timeout)
        clock[0] += 2.0

    def get(*, timeout):
        budgets.append(timeout)
        clock[0] += 1.0
        return (1, "score", 0.75)

    v._lock = Lock()
    v._requests = SimpleNamespace(put=put)
    v._responses = SimpleNamespace(get=get)
    assert v._predict_with_timeout("a", "b") == 0.75
    assert budgets == pytest.approx([10.0, 6.0, 4.0])
    assert v._lock.released


def test_worker_startup_consumes_deadline_and_releases_lock(monkeypatch):
    v = verifier()
    clock, stopped = [0.0], []
    monkeypatch.setattr(ce, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    v._process = None
    v._stop_worker = lambda: stopped.append(True)
    v._start_worker = lambda: clock.__setitem__(0, 11.0)
    v._requests = SimpleNamespace(put=lambda *a, **kw: pytest.fail("Deadline already expired"))
    with pytest.raises(VerifierUnavailableError, match="deadline"):
        v._predict_with_timeout("a", "b")
    assert stopped == [True, True]
    assert v._lock.acquire(blocking=False)
    v._lock.release()


def test_timeout_cleanup_never_waits_indefinitely_for_process_or_queue():
    v = verifier()
    joins, cancelled, closed = [], [], []
    v._process = SimpleNamespace(
        is_alive=lambda: True, terminate=lambda: None, kill=lambda: None,
        join=lambda *, timeout: joins.append(timeout),
    )
    queue = SimpleNamespace(
        cancel_join_thread=lambda: cancelled.append(True),
        close=lambda: closed.append(True),
    )
    v._requests = v._responses = queue
    v._stop_worker()
    assert joins and all(0 < timeout <= 0.2 for timeout in joins)
    assert len(cancelled) == len(closed) == 2
    assert v._process is v._requests is v._responses is None
