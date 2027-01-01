import json
import sqlite3

from app.tuning import pairs as P


def make_db(path):
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE cache_entries (id INTEGER PRIMARY KEY, query TEXT)")
    c.execute("CREATE TABLE request_logs (request_id TEXT, timestamp TEXT, query_text TEXT, cache_zone TEXT, similarity REAL, risk_features_json TEXT,"
              " verifier_verdict TEXT, verifier_score REAL, route TEXT, served_entry_id INTEGER)")
    c.execute("INSERT INTO cache_entries VALUES (1, 'Is delhi not the capital of india?'), (2, 'What is Docker?')")
    rows = [
        ("r1", "delhi is the capital of india?", "SERVE", 0.95, json.dumps({"candidate_conflict": "negation_mismatch", "matched_candidate": {"entry_id": 1, "query": "Is delhi not the capital of india?"}}), None, None, "large-model", None),
        ("r2", "what is docker", "SERVE", 0.97, None, None, None, "cache", 2),                       # old row, served: recovered through the join
        ("r3", "explain kubernetes pods", "VERIFY", 0.85, None, "UNSAFE", 0.4, "large-model", None),  # old row, not served: no candidate recoverable
        ("r4", "brand new question", None, None, None, None, None, "large-model", None),            # no similarity at all
        ("r5", "What is Docker?", "SERVE", 1.0, json.dumps({"matched_candidate": {"entry_id": 2, "query": "what is docker?"}}), None, None, "cache", 2),  # same text
        ("r6", "delhi is the capital of india?", "SERVE", 0.95, json.dumps({"matched_candidate": {"entry_id": 1, "query": "Is delhi not the capital of india?"}}), None, None, "large-model", None),  # repeat
    ]
    c.executemany("INSERT INTO request_logs VALUES (?,?,?,?,?,?,?,?,?,?)", [(r[0], "t", r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]) for r in rows])
    c.commit(); c.close()


def test_mine_recovers_candidates_and_skips_the_unrecoverable(tmp_path):
    db = tmp_path / "x.db"; make_db(db)
    out = P.mine_from_db(db)
    assert [(p["query_a"], p["query_b"]) for p in out] == [
        ("delhi is the capital of india?", "Is delhi not the capital of india?"),
        ("what is docker", "What is Docker?"), ("What is Docker?", "what is docker?")]
    assert len(out) == 3  # Case differences are retained; r3/r4 are unrecoverable and r6 repeats r1.
    assert all(p["pair_direction"] == P.PAIR_DIRECTION for p in out)
    first = out[0]
    assert first["label"] is None and first["evidence"]["guard"] == "negation_mismatch" and first["evidence"]["similarity"] == 0.95


def test_min_similarity_and_limit(tmp_path):
    db = tmp_path / "x.db"; make_db(db)
    assert len(P.mine_from_db(db, min_similarity=0.96)) == 2
    assert len(P.mine_from_db(db, limit=1)) == 1


def test_finalize_keeps_only_labelled_pairs_and_strips_evidence():
    kept, stats = P.finalize_labelled([
        {"query_a": "a", "query_b": "b", "label": "equivalent", "category": "x", "source": "log", "evidence": {"zone": "SERVE"}},
        {"query_a": "c", "query_b": "d", "label": None},
        {"query_a": "e", "query_b": "f", "label": ""},
        {"query_a": "g", "query_b": "h", "label": "maybe"}])
    assert stats == {"kept": 1, "unlabelled": 2, "invalid": 1}
    assert kept == [{"query_a": "b", "query_b": "a", "label": "equivalent", "category": "x", "source": "log",
                     "pair_direction": P.PAIR_DIRECTION}]


def test_database_is_opened_read_only(tmp_path):
    db = tmp_path / "x.db"; make_db(db)
    P.mine_from_db(db)
    c = sqlite3.connect(db); assert c.execute("select count(*) from request_logs").fetchone()[0] == 6
