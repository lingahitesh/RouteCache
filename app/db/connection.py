"""
Database connection management.

The singleton lock protects connection initialization only. Callers that need
multi-statement transaction isolation must provide their own operation lock or
use a dedicated connection.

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
    with _lock:
        if _conn is None:
            config = load_config()
            _conn = init_db(config.logging.db_path)
        return _conn