import importlib.util
import sys
import types

import pytest


def _stub(name):
    if name in sys.modules or importlib.util.find_spec(name) is not None:
        return
    mod = types.ModuleType(name)
    mod.__getattr__ = lambda attr: type(attr, (), {})
    sys.modules[name] = mod


_stub("faiss"); _stub("sentence_transformers"); _stub("httpx")

from app.cache.cache_manager import CacheManager
from app.risk.parity import candidate_conflict, normalize_query
from app.tuning import calibrate as C
from app.tuning.optimizer import Obs, TuneParams, next_thresholds, propose, step_toward
from app.tuning.tuner import make_canary

PY_A = "What does this print?\ndef f(x):\n    for i in range(x):\n        pass\n    return x"
PY_B = "What does this print?\ndef f(x):\n    for i in range(x):\n    pass\n    return x"


# whitespace
def test_plain_text_still_collapses_whitespace():
    assert normalize_query("  delhi   is\nthe capital?\n") == "delhi is the capital?"


def test_code_keeps_indentation_and_guard_sees_the_difference():
    assert normalize_query(PY_A) != normalize_query(PY_B)
    assert "    for i" in normalize_query(PY_A)
    assert candidate_conflict(normalize_query(PY_A), normalize_query(PY_B)) == "layout_mismatch"
    assert candidate_conflict(normalize_query(PY_A), normalize_query(PY_A + "  \n")) is None     # trailing blanks are noise


def test_plain_paraphrases_do_not_trigger_the_layout_rule():
    assert candidate_conflict("what is the capital of france", "capital of france?") != "layout_mismatch"


# calibration rounding
def _pf(score, label):
    return C.PairFeatures("a", "b", label, 0.9, None, score, None)


def test_exported_threshold_never_admits_more_wrong_pairs_than_were_certified():
    good = [_pf(0.95 + i * 1e-6, 1) for i in range(300)]
    bad = [_pf(0.90004, 0) for _ in range(5)]
    op = C.verifier_operating_point(good + bad, ceiling=0.02, min_served=20)
    served = [p for p in good + bad if p.verifier_score >= op["pass_threshold"]]
    assert op["served"] == len(served) and op["wrong"] == sum(p.label == 0 for p in served)
    assert op["wrong_rate_upper"] <= 0.02


def test_rounding_example_from_review():
    # 100 right at 0.95, 50 wrong at exactly 0.9 (just below the threshold 0.90004 chosen by an exact search)
    pairs = [_pf(0.95, 1) for _ in range(100)] + [_pf(0.90004, 1) for _ in range(100)] + [_pf(0.9, 0) for _ in range(50)]
    op = C.verifier_operating_point(pairs, ceiling=0.02, min_served=20)
    assert op["wrong"] == 0 and op["pass_threshold"] >= 0.90004


# tuner
def test_no_evidence_holds_a_hand_set_t_high_of_1():
    P = TuneParams()
    prop = propose([], 0.82, 1.0, P)
    assert prop.t_high == 1.0
    assert next_thresholds(prop, 0.82, 1.0, P)[1] == 1.0
    assert step_toward(1.0, 1.0, P, P.t_high_bounds) == 1.0


def test_bounds_still_limit_moves_inside_the_range():
    P = TuneParams()
    assert step_toward(0.985, 1.5, P, P.t_high_bounds) <= P.t_high_bounds[1]


def test_violated_t_high_above_the_cap_is_not_loosened():
    P = TuneParams()
    obs = [Obs(sim=0.97, ok=(i % 2 == 0), weight=1.0) for i in range(200)]
    assert propose(obs, 0.82, 1.0, P).t_high >= 1.0


def test_canary_counts_different_as_wrong_and_rejects_unknown_labels():
    emb = lambda q: [1.0, 0.0]
    pairs = [{"query_a": "a", "query_b": "b", "label": "different"}]
    assert make_canary(pairs, emb, lambda a, b: True)(0.5, 0.9)["wrong"] == 1
    with pytest.raises(ValueError):
        make_canary([{"query_a": "a", "query_b": "b", "label": "diffrent"}], emb, lambda a, b: True)


# eviction
def test_eviction_removes_from_the_index_while_holding_the_cache_lock():
    seen = []

    class FakeLock:
        def __init__(self): self.depth = 0
        def __enter__(self): self.depth += 1
        def __exit__(self, *a): self.depth -= 1

    mgr = CacheManager.__new__(CacheManager)
    mgr._lock = FakeLock()
    mgr.config = type("c", (), {"cache": type("k", (), {"max_entries": 1, "eviction": "lru"})()})()
    mgr.metadata = type("m", (), {"count": lambda s: 3, "candidates_for_eviction": lambda s, p, n: [1, 2], "delete": lambda s, i: None})()
    mgr.index = type("i", (), {"remove": lambda s, i: seen.append(mgr._lock.depth)})()
    assert mgr.evict_if_needed() == 2
    assert seen == [1, 1]


# retrieval widening and reuse counting
from types import SimpleNamespace as NS  # noqa: E402


def _manager(n_other, top_k=5):
    """An index with n_other entries from ANOTHER context that are closer than one valid entry (id 0)."""
    ids = list(range(1, n_other + 1)) + [0]                      # closest first
    scores = {eid: 1.0 - 0.001 * pos for pos, eid in enumerate(ids)}
    calls, touched = [], []

    class Idx:
        size = len(ids)
        def search_timed(self, vec, top_k):
            calls.append(top_k)
            return [(e, scores[e]) for e in ids[:top_k]], 0.1
        def remove(self, e): pass

    from app.cache.models import context_hash as ch
    want = ch(NS(system_prompt=None, conversation_history=None, temperature=0.0))

    class Meta:
        def get_by_ids(self, entry_ids):
            return {e: NS(entry_id=e, system_context_hash=(want if e == 0 else "other"), similarity=0.0) for e in entry_ids}
        def touch(self, e): touched.append(e)

    m = CacheManager.__new__(CacheManager)
    import threading
    m._lock = threading.RLock()
    m.config = NS(cache=NS(top_k=top_k))
    m.embedder = NS(embed_timed=lambda q: ([0.0], 0.1))
    m.index, m.metadata = Idx(), Meta()
    return m, calls, touched


def test_valid_candidate_hidden_behind_other_contexts_is_found():
    m, calls, touched = _manager(n_other=12)
    cand, *_ = m.lookup("q", NS(system_prompt=None, conversation_history=None, temperature=0.0))
    assert cand is not None and cand.entry_id == 0
    assert calls == [5, 13] or calls[0] == 5 and calls[-1] > 5
    assert touched == []                       # a looked-up candidate is not a reuse


def test_no_widening_when_the_first_search_already_has_a_match():
    m, calls, _ = _manager(n_other=2)
    cand, *_ = m.lookup("q", NS(system_prompt=None, conversation_history=None, temperature=0.0))
    assert cand.entry_id == 0 and calls == [5]


def test_record_reuse_touches_once():
    m, _, touched = _manager(n_other=0)
    m.record_reuse(0)
    assert touched == [0]


# Threshold and input-boundary regressions
def test_whitespace_inside_quotes_is_kept_and_guarded():
    a, b = normalize_query('what is len("a  b")?'), normalize_query('what is len("a b")?')
    assert a != b and '"a  b"' in a
    assert candidate_conflict(a, b) == "quoted_whitespace_mismatch"
    c, d = normalize_query("what's the length of 'a  b'"), normalize_query("what's the length of 'a b'")
    assert candidate_conflict(c, d) == "quoted_whitespace_mismatch"


def test_apostrophes_are_not_quotes_and_spacing_outside_quotes_still_collapses():
    assert normalize_query("it's  France's   capital  ") == "it's France's capital"
    assert normalize_query('say  "a  b"   now') == 'say "a  b" now'
    assert candidate_conflict("what does 'x' mean", "what does x mean") != "quoted_whitespace_mismatch"
    assert candidate_conflict(normalize_query('len("a  b") ?'), normalize_query('len( "a  b")  ?')) != "quoted_whitespace_mismatch"


def test_evidence_backed_loosening_from_1_is_allowed_one_step_at_a_time():
    P = TuneParams()
    obs = [Obs(sim=0.85 + 0.0004 * i, ok=True) for i in range(400)]
    prop = propose(obs, 0.82, 1.0, P)
    assert prop.t_high < 1.0
    lo, hi = next_thresholds(prop, 0.82, 1.0, P)
    assert 1.0 - P.max_loosen - 1e-9 <= hi < 1.0               # one rate-limited step down, not a jump to 0.99


def test_no_evidence_still_holds_and_bounds_still_stop_outward_moves():
    P = TuneParams()
    assert next_thresholds(propose([], 0.82, 1.0, P), 0.82, 1.0, P)[1] == 1.0
    assert step_toward(0.985, 1.5, P, P.t_high_bounds) == P.t_high_bounds[1]
    assert step_toward(1.0, 1.5, P, P.t_high_bounds) == 1.0       # never pushed further above the cap


# response length, sqlite paths
def test_long_answer_is_valid_in_a_response_but_not_in_a_request():
    import pydantic
    from app.api.models import ChatMessage, ChatResponseChoice, ResponseMessage
    long = "x" * 20_001
    assert ChatResponseChoice(message=ResponseMessage(role="assistant", content=long)).message.content == long
    with pytest.raises(pydantic.ValidationError):
        ChatMessage(role="user", content=long)


def test_mining_a_database_whose_path_contains_a_hash(tmp_path):
    import sqlite3
    from app.tuning.pairs import mine_from_db
    d = tmp_path / "a#b c"
    d.mkdir()
    db = d / "logs.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE request_logs (request_id, timestamp, query_text, cache_zone, similarity, risk_features_json, "
                "verifier_verdict, verifier_score, route, served_entry_id)")
    con.execute("CREATE TABLE cache_entries (id INTEGER, query TEXT)")
    con.commit(); con.close()
    assert mine_from_db(db) == []
