"""
SQLite schema and migrations for request logs, cache entries and evaluation labels.
"""

import sqlite3
from pathlib import Path


SCHEMA_VERSION = 3

CREATE_TABLES = """
-- ─── Request Logs ────────────────────────────────────────────────────
-- Every single request that hits the proxy, with full decision trace.
-- This is the primary data source for error analysis (SRS Section 8.5).

CREATE TABLE IF NOT EXISTS request_logs (
    request_id             TEXT PRIMARY KEY,
    timestamp              TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    query_text             TEXT NOT NULL,
    query_hash             TEXT NOT NULL,
    cache_zone             TEXT,                   -- SERVE / VERIFY / MISS / NULL
    similarity             REAL,
    risk_features_json     TEXT,                   -- JSON: {"has_number": true, ...}
    risk_score             REAL,
    thresholds_json        TEXT,                   -- JSON: {"t_low": 0.82, "t_high": 0.93}
    verifier_verdict       TEXT,                   -- SAFE / UNSAFE / NULL
    verifier_score         REAL,
    verifier_ran           BOOLEAN NOT NULL DEFAULT 0,  -- TRUE if verifier was invoked
    route                  TEXT,                   -- small-model / large-model / cache
    router_score           REAL,
    served_entry_id        INTEGER,                -- FK to cache_entries.id if served from cache
    model_used             TEXT,                   -- actual model name called
    cost_usd               REAL NOT NULL DEFAULT 0,
    baseline_cost_usd      REAL NOT NULL DEFAULT 0,
    latency_embed_ms       REAL,
    latency_faiss_ms       REAL,
    latency_risk_ms        REAL,
    latency_verify_ms      REAL,
    latency_route_ms       REAL,
    latency_model_ms       REAL,
    latency_total_ms       REAL NOT NULL DEFAULT 0,
    FOREIGN KEY (served_entry_id) REFERENCES cache_entries(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON request_logs(timestamp);
CREATE INDEX IF NOT EXISTS idx_logs_query_hash ON request_logs(query_hash);

-- ─── Cache Entries ───────────────────────────────────────────────────
-- Metadata for every cached (query, answer) pair. The actual embedding
-- vector lives in the FAISS index, not here — this table stores everything
-- else: the text, provenance, TTL, access stats.
--
-- FR-2.11: source_model + route_decision + from_cache = full provenance.
-- FR-2.4: system_context_hash ensures different contexts don't collide.

CREATE TABLE IF NOT EXISTS cache_entries (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    query                  TEXT NOT NULL,
    embedding_id           INTEGER NOT NULL UNIQUE,  -- retained for compatibility; equals cache_entries.id
    answer                 TEXT NOT NULL,
    source_model           TEXT NOT NULL CHECK (source_model IN ('small', 'large')),
    route_decision         TEXT NOT NULL CHECK (route_decision IN ('small', 'large', 'cache')),
    from_cache             BOOLEAN NOT NULL DEFAULT 0,
    system_context_hash    TEXT,
    temperature            REAL,
    created_at             TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_accessed_at       TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    access_count           INTEGER NOT NULL DEFAULT 0,
    verification_status    TEXT NOT NULL DEFAULT 'unverified'
                                CHECK (verification_status IN ('unverified', 'safe', 'unsafe')),
    ttl_expires_at         TIMESTAMP,
    generation_tokens_in   INTEGER CHECK (generation_tokens_in IS NULL OR generation_tokens_in >= 0),
    generation_tokens_out  INTEGER CHECK (generation_tokens_out IS NULL OR generation_tokens_out >= 0)
);
CREATE INDEX IF NOT EXISTS idx_cache_last_accessed ON cache_entries(last_accessed_at);
CREATE INDEX IF NOT EXISTS idx_cache_access_count ON cache_entries(access_count);
CREATE INDEX IF NOT EXISTS idx_cache_ttl ON cache_entries(ttl_expires_at);
CREATE INDEX IF NOT EXISTS idx_cache_source_model ON cache_entries(source_model);
CREATE INDEX IF NOT EXISTS idx_cache_unsafe ON cache_entries(id) WHERE verification_status='unsafe';

-- ─── Wrong-Hit Labels ────────────────────────────────────────────────
-- Populated asynchronously during offline evaluation.
-- Separate from request_logs because these labels arrive after the fact.

CREATE TABLE IF NOT EXISTS wrong_hit_labels (
    request_id             TEXT PRIMARY KEY,
    served_entry_id        INTEGER NOT NULL,
    pair_level_label       TEXT CHECK (pair_level_label IN ('equivalent', 'non_equivalent', 'unlabeled')),
    answer_level_verdict   TEXT CHECK (answer_level_verdict IN ('correct', 'wrong', 'insufficient', 'unjudged')),
    labeled_at             TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (request_id) REFERENCES request_logs(request_id) ON DELETE CASCADE,
    FOREIGN KEY (served_entry_id) REFERENCES cache_entries(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_wrong_sources ON wrong_hit_labels(served_entry_id)
    WHERE pair_level_label='equivalent' AND answer_level_verdict='wrong';

-- Eviction removes feedback linked by foreign key. Retain only a digest of
-- a rejected source so that the same generation cannot be cached again.
CREATE TABLE IF NOT EXISTS rejected_sources (
    fingerprint BLOB PRIMARY KEY
) WITHOUT ROWID;

-- ─── Schema Version ─────────────────────────────────────────────────

-- ─── Tuning Observations ──────────────────────────────────────────────
-- Labeled examples for threshold optimization (adaptive tuning system).
-- Populated by verifier feedback, human labels, and offline evaluation.

CREATE TABLE IF NOT EXISTS tuning_observations (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts             TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    request_id     TEXT,                    -- live request linkage only; nullable for offline labels
    observation_key TEXT NOT NULL UNIQUE,   -- deduplication key for live and offline evidence
    dataset_split  TEXT NOT NULL DEFAULT 'live' CHECK (dataset_split IN ('live', 'development', 'test', 'legacy')),
    similarity     REAL NOT NULL,
    ok             INTEGER NOT NULL,
    source         TEXT NOT NULL,
    propensity     REAL NOT NULL DEFAULT 1.0,
    risk_flags     INTEGER NOT NULL DEFAULT 0,
    verifier_score REAL
);
CREATE INDEX IF NOT EXISTS idx_tuning_obs_sim ON tuning_observations(similarity);
CREATE INDEX IF NOT EXISTS idx_tuning_obs_ts ON tuning_observations(ts);

-- ─── Threshold History ──────────────────────────────────────────────────
-- Audit trail of threshold changes (for rollback and analysis).

CREATE TABLE IF NOT EXISTS threshold_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    t_low      REAL NOT NULL,
    t_high     REAL NOT NULL,
    mode       TEXT NOT NULL,              -- fixed | adaptive | tuned
    reason     TEXT NOT NULL,              -- why this change was made
    stats_json TEXT,                       -- JSON: optimization metrics
    applied    INTEGER NOT NULL            -- 1 = applied to running system, 0 = proposed/rejected
);
CREATE INDEX IF NOT EXISTS idx_threshold_history_ts ON threshold_history(ts);


CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def init_db(db_path: str = "data/routecache.db") -> sqlite3.Connection:
    """
    Initialize the SQLite database: create tables if they don't exist,
    enable WAL mode, check schema version.

    Args:
        db_path: Path to the SQLite file. Created if it doesn't exist.

    Returns:
        An open sqlite3.Connection with WAL mode and foreign keys enabled.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")

    # Create all tables
    conn.executescript(CREATE_TABLES)

    # Check/set schema version
    cursor = conn.execute(
        "SELECT value FROM schema_meta WHERE key = 'schema_version'"
    )
    row = cursor.fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),)
        )
        conn.commit()
    else:
        existing = int(row[0])
        while existing < SCHEMA_VERSION:
            _backup_before_migration(conn, Path(db_path), existing)
            if existing == 1:
                _migrate_v1_to_v2(conn)
            elif existing == 2:
                _migrate_v2_to_v3(conn)
            else:
                raise RuntimeError(f"No migration defined from schema v{existing}.")
            existing += 1
            conn.execute(
                "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
                (str(existing),),
            )
            conn.commit()
        if existing != SCHEMA_VERSION:
            raise RuntimeError(
                f"Schema version mismatch: DB has v{existing}, code expects v{SCHEMA_VERSION}."
            )
    return conn


def _backup_before_migration(source: sqlite3.Connection, db_path: Path, version: int) -> None:
    """Create a transactionally consistent standalone snapshot before a migration."""
    backup_path = db_path.with_suffix(f"{db_path.suffix}.v{version}-backup")
    if not db_path.exists() or backup_path.exists():
        return
    destination = sqlite3.connect(backup_path)
    try:
        source.backup(destination)
    finally:
        destination.close()


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """Replace the tuning table so offline labels are valid and isolated."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(tuning_observations)")}
    if "observation_key" in columns:
        return
    conn.executescript("""
        CREATE TABLE tuning_observations_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            request_id TEXT,
            observation_key TEXT NOT NULL UNIQUE,
            dataset_split TEXT NOT NULL DEFAULT 'legacy'
                CHECK (dataset_split IN ('live', 'development', 'test', 'legacy')),
            similarity REAL NOT NULL,
            ok INTEGER NOT NULL,
            source TEXT NOT NULL,
            propensity REAL NOT NULL DEFAULT 1.0,
            risk_flags INTEGER NOT NULL DEFAULT 0,
            verifier_score REAL
        );
        INSERT INTO tuning_observations_v2
            (id, ts, request_id, observation_key, dataset_split, similarity, ok, source, propensity, risk_flags, verifier_score)
        SELECT id, ts, request_id, 'legacy:' || id, 'legacy', similarity, ok, source, propensity, risk_flags, verifier_score
        FROM tuning_observations;
        DROP TABLE tuning_observations;
        ALTER TABLE tuning_observations_v2 RENAME TO tuning_observations;
        CREATE INDEX IF NOT EXISTS idx_tuning_obs_sim ON tuning_observations(similarity);
        CREATE INDEX IF NOT EXISTS idx_tuning_obs_ts ON tuning_observations(ts);
    """)



def _migrate_v2_to_v3(conn: sqlite3.Connection) -> None:
    """Add nullable generation token metadata for newly cached responses."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(cache_entries)")}
    if "generation_tokens_in" not in columns:
        conn.execute("ALTER TABLE cache_entries ADD COLUMN generation_tokens_in INTEGER")
    if "generation_tokens_out" not in columns:
        conn.execute("ALTER TABLE cache_entries ADD COLUMN generation_tokens_out INTEGER")
