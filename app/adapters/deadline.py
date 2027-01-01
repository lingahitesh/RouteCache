"""Bound caller waiting time, including synchronous transports that cannot cancel.

An abandoned HTTP call may finish in the background. A bounded set of daemon
workers prevents unbounded thread growth; socket timeouts also use the remaining
budget. A timeout is not proof that the provider stopped processing or billing.
"""
import contextvars
import queue
import threading
import time

from app.errors import ProviderTimeoutError

_deadline = contextvars.ContextVar("provider_deadline", default=None)
_slots = threading.BoundedSemaphore(8)


def remaining(deadline):
    budget = deadline - time.monotonic()
    if budget <= 0:
        raise ProviderTimeoutError("Provider request deadline exceeded.")
    return budget


def request_timeout(default):
    deadline = _deadline.get()
    return min(default, remaining(deadline)) if deadline is not None else default


def effective_deadline(timeout_ms):
    own = time.monotonic() + timeout_ms / 1000
    inherited = _deadline.get()
    return min(own, inherited) if inherited is not None else own


def call_provider(adapter, messages, temperature, deadline):
    remaining(deadline)
    token = _deadline.set(deadline)
    try:
        return adapter.call(messages, temperature=temperature)
    finally:
        _deadline.reset(token)


def bounded_call(function, deadline):
    if not _slots.acquire(timeout=remaining(deadline)):
        raise ProviderTimeoutError("Provider capacity wait exceeded the deadline.")
    result = queue.Queue(maxsize=1)
    context = contextvars.copy_context()

    def work():
        token = _deadline.set(deadline)
        try:
            remaining(deadline)
            result.put((True, function()))
        except Exception as exc:
            result.put((False, exc))
        finally:
            _deadline.reset(token)
            _slots.release()

    try:
        threading.Thread(target=context.run, args=(work,), daemon=True).start()
    except Exception:
        _slots.release()
        raise
    try:
        ok, value = result.get(timeout=remaining(deadline))
    except queue.Empty as exc:
        raise ProviderTimeoutError("Provider call exceeded the deadline.") from exc
    remaining(deadline)
    if not ok:
        raise value
    return value
