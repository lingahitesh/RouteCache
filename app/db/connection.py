"""
Database connection management.

Fix 2.1: Added RLock for thread-safe access to shared SQLite connection.
WAL mode helps with concurrent reads, but we need a lock for write safety.

Build Plan: Step 5
"""

import threading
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
    if _conn is None:
        config = load_config()
        _conn = init_db(config.logging.db_path)
    return _conn