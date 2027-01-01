"""Real token counts instead of the fixed 500/200: the estimator, the policy's expected costs, and the cache summary that warm-starts it."""
import importlib.util
import sys
import types
from datetime import datetime, timezone

import pytest



def _stub(name):
    """Stand in for a heavy package only when it is not installed (this file needs none of them to run)."""
    if name not in sys.modules and importlib.util.find_spec(name) is None:
        mod = types.ModuleType(name)
        mod.__getattr__ = lambda item: type(item, (Exception,), {"__init__": lambda self, *a, **k: None})
        sys.modules[name] = mod


for _name in ("sentence_transformers", "faiss", "httpx"):
    _stub(_name)

from app.decision.token_estimator import TokenEstimator  # noqa: E402


def test_default_until_data_exists():
    e = TokenEstimator()
    est = e.estimate("large")
    assert (est.tokens_in, est.tokens_out, est.source) == (500, 200, "default")


def test_observed_mean_replaces_the_default_after_min_samples():
    e = TokenEstimator(min_samples=3)
    for tin, tout in ((80, 30), (100, 50), (60, 40)):
        assert e.observe("large", tin, tout)
    est = e.estimate("large")
    assert est.source == "observed" and est.tokens_in == pytest.approx(80) and est.tokens_out == pytest.approx(40)


def test_below_min_samples_uses_pooled_mean_then_default():
    e = TokenEstimator(min_samples=4)
    e.observe("large", 100, 100); e.observe("large", 100, 100)
    assert e.estimate("large").source == "default"            # 2 calls < 4
    e.observe("small", 200, 20); e.observe("small", 200, 20)
    est = e.estimate("large")                                  # 4 calls overall, 2 for large: pooled
    assert est.source == "pooled" and est.tokens_in == pytest.approx(150) and est.tokens_out == pytest.approx(60)


def test_moving_average_follows_recent_calls():
    e = TokenEstimator(window=10, min_samples=1)
    for _ in range(200):
        e.observe("large", 100, 100)
    for _ in range(100):
        e.observe("large", 300, 300)
    assert e.estimate("large").tokens_out > 280               # forgot the old regime, a plain mean would say 233


@pytest.mark.parametrize("tin,tout", [(None, 5), (5, None), (-1, 5), (5, -1), (0, 0), (True, 5), ("7", 5)])
def test_bad_counts_are_ignored(tin, tout):
    e = TokenEstimator()
    assert e.observe("large", tin, tout) is False
    assert e.describe() == {}


def test_entry_output_length_overrides_only_the_output_side():
    e = TokenEstimator(min_samples=1)
    e.observe("large", 80, 40)
    est = e.estimate("large", entry_tokens_out=140)
    assert (est.tokens_in, est.tokens_out, est.source) == (80, 140, "observed+entry")
    assert e.estimate("large", entry_tokens_out=None).tokens_out == 40
    assert e.estimate("large", entry_tokens_out=0).tokens_out == 0     # a real zero-length answer is data, not "missing"


def test_warm_start_fills_gaps_but_never_overrides_live_data():
    e = TokenEstimator(min_samples=1)
    e.observe("large", 10, 10)
    e.warm_start({"large": (50, 999, 999), "small": (20, 70, 30), "weird": (0, 5, 5), "bad": (5, -1, 5)})
    assert e.estimate("large").tokens_in == 10
    assert e.estimate("small").tokens_in == 70 and e.estimate("small").source == "observed"
    assert set(e.describe()) == {"large", "small"}


@pytest.fixture
def policy():
    from app.decision.expected_cost import ExpectedCostPolicy
    p = ExpectedCostPolicy()
    p.router = types.SimpleNamespace(predict=lambda f: 0.2)
    return p


def _candidate(out_tokens=None):
    from app.cache.models import CacheCandidate, Provenance
    return CacheCandidate(entry_id=1, query="q", answer="a", similarity=0.9,
                          provenance=Provenance("large", "large", False, datetime.now(timezone.utc)),
                          generation_tokens_in=80, generation_tokens_out=out_tokens)


def test_policy_costs_follow_real_usage(policy):
    cfg = policy.config.models["large"]
    assert policy.model_cost("large") == pytest.approx(500 * cfg.price_in + 200 * cfg.price_out)   # nothing observed yet
    for _ in range(10):
        policy.observe_usage("large", 80, 40)
    assert policy.model_cost("large") == pytest.approx(80 * cfg.price_in + 40 * cfg.price_out)
    assert policy.model_cost("large", entry_tokens_out=140) == pytest.approx(80 * cfg.price_in + 140 * cfg.price_out)
    policy.observe_usage("large", None, None)                                                      # a failed call changes nothing
    assert policy.model_cost("large") == pytest.approx(80 * cfg.price_in + 40 * cfg.price_out)


def test_expected_costs_use_the_cached_answers_real_length(policy):
    for _ in range(10):
        policy.observe_usage("large", 80, 40); policy.observe_usage("small", 80, 40)
    short = policy._expected_costs(_candidate(out_tokens=20), 0.2, 0.0, 0.82, 0.93)
    long_ = policy._expected_costs(_candidate(out_tokens=900), 0.2, 0.0, 0.82, 0.93)
    assert long_["large"] > short["large"] and long_["small"] > short["small"]
    assert long_["verify"] == short["verify"]                        # verifying does not depend on answer length
    unknown = policy._expected_costs(_candidate(out_tokens=None), 0.2, 0.0, 0.82, 0.93)
    assert short["large"] < unknown["large"] < long_["large"]        # legacy entry: falls back to the learned mean (40)


def test_warm_start_from_the_cache_sets_policy_costs(policy):
    policy.warm_start_tokens({"large": (30, 78.0, 62.0), "small": (4, 70.0, 50.0)})
    cfg = policy.config.models["large"]
    assert policy.model_cost("large") == pytest.approx(78 * cfg.price_in + 62 * cfg.price_out)


def test_metadata_store_summary_round_trip(tmp_path, monkeypatch):
    from app.cache import metadata_store
    from app.cache.models import Provenance, RequestContext
    from app.db.schema import init_db
    conn = init_db(str(tmp_path / "t.db"))
    from app.db import connection
    monkeypatch.setattr(connection, "_conn", conn)
    store = metadata_store.MetadataStore()
    now = datetime.now(timezone.utc)
    ctx = RequestContext()
    store.put("q1", "a", ctx, Provenance("large", "large", False, now), 3600, 100, 40)
    store.put("q2", "a", ctx, Provenance("large", "large", False, now), 3600, 60, 20)
    store.put("q3", "a", ctx, Provenance("small", "small", False, now), 3600, 50, 10)
    store.put("legacy", "a", ctx, Provenance("large", "large", False, now), 3600, None, None)   # unknown usage is excluded, not counted as 0
    assert store.token_usage_summary() == {"large": (2, 80.0, 30.0), "small": (1, 50.0, 10.0)}
    conn.close()
