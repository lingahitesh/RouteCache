"""
Database connection management.

Runtime callers use db_session() to hold the connection lock through execution,
result fetching and transaction completion. WAL does not isolate threads sharing
one connection.
"""

import threading
from contextlib import contextmanager
from app.db.schema import init_db
from config.config import load_config

_conn = None
_lock = threading.RLock()


def get_db():
    """
    Get the singleton database connection.
    Initializes on first call (creates tables if needed).
    """
    global _conn
    with _lock:
        if _conn is None:
            config = load_config()
            _conn = init_db(config.logging.db_path)
        return _conn


@contextmanager
def db_session():
    """Serialize one complete operation; commit on success, roll back on error.

    Do not return a live cursor from this scope. Fetch results while holding the
    lock. get_db() remains available for standalone maintenance scripts.
    """
    with _lock:
        db = get_db()
        with db:
            yield db
