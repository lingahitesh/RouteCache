import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from app.cache.models import RequestContext
from app.decision.base import Action
from eval.baselines import live
from eval.finalization import ROOT, load_groups
from eval.judge.grading import prepare_review


def test_matched_plan_balances_categories_and_preserves_original_questions():
    groups = load_groups(ROOT / "eval/holdout_v1.json")
    assert live.plan(groups)["requests"] == 810
    plan = live.plan(groups, 5, repeats=True)
    assert plan == live.plan(groups, 5, repeats=True)
    assert plan["requests"] == 180
    assert len({g["category"] for g in groups if g["id"] in plan["group_ids"]}) == 5
    assert {item["kind"] for item in plan["items"]} == {"seed", "same", "different", "repeat"}
    assert len({item["id"] for item in plan["items"]}) == 20
    assert plan["items"][0]["query"] == plan["items"][3]["query"]
    assert set(plan["random_tiers"]) == {"small", "large"}
    for tier in plan["random_tiers"]:
        assert live.options("random", tier) == {"force_model": tier, "bypass_cache": True}
    with pytest.raises(ValueError):
        live.plan(groups, 0)


def test_plan_is_free_and_refuses_oversized_live_runs(tmp_path, capsys):
    output = tmp_path / "unused"
    args = ["--run", str(output), "--dataset", str(ROOT / "eval/holdout_v1.json")]
    live.main(args)
    assert "Plan only" in capsys.readouterr().out
    for extra in ([], ["--max-attempts", "200"], ["--groups", "1", "--max-attempts", "201"]):
        with pytest.raises(SystemExit):
            live.main(args + ["--execute"] + extra)
        assert "max-attempts" in capsys.readouterr().err
    assert not output.exists()


@pytest.fixture
def routes():
    cache = SimpleNamespace(ttl_seconds=100, ttl_seconds_temporal=10)
    return SimpleNamespace(
        cache_manager=Mock(), decision_policy=Mock(), candidate_conflict=Mock(return_value="case"),
        resolve_thresholds=Mock(return_value=(.9, 1.)), metrics_recorder=Mock(),
        config=SimpleNamespace(cache=cache, embedding=SimpleNamespace(dimension=4)))


def test_exact_requires_same_normalized_query_and_context_and_live_entry(routes):
    cache = routes.cache_manager
    cache.metadata.put.return_value = 15
    cache.metadata.get.return_value = SimpleNamespace(query="Q", similarity=0)
    context = RequestContext(system_prompt="first", generation_namespace="v1")
    with live.strategy(routes, "exact"):
        cache.store("Q", "uppercase", context, Mock(), has_temporal_risk=True)
        assert cache.metadata.put.call_args.args[4] == 10
        assert cache.lookup("q", context)[0] is None
        assert cache.lookup("Q", RequestContext(system_prompt="other", generation_namespace="v1"))[0] is None
        assert cache.lookup("Q", RequestContext(system_prompt="first", generation_namespace="v2"))[0] is None
        candidate = cache.lookup("Q", context)[0]
        assert candidate.similarity == 1.0
        decision = routes.decision_policy.decide(candidate=candidate, zone="SERVE", risk_score=.5)
        assert decision.action == Action.SERVE
        cache.metadata.get.return_value = None
        assert cache.lookup("Q", context)[0] is None
    with live.strategy(routes, "exact"):
        cache.metadata.get.return_value = candidate
        assert cache.lookup("Q", context)[0] is None


def test_raw_cutoff_is_inclusive_and_misses_use_the_original_router(routes):
    original = routes.decision_policy.decide
    kw = dict(effective_t_low=.82, zone="VERIFY", risk_score=.5)
    with live.strategy(routes, "unverified"):
        assert routes.candidate_conflict("Q", "q") is None
        assert routes.resolve_thresholds(base_t_low=.82, base_t_high=1., risk_score=1.) == (.82, 1.)
        hit = routes.decision_policy.decide(candidate=SimpleNamespace(similarity=.82), **kw)
        assert hit.action == Action.SERVE and hit.verifier_result is None
        original.assert_not_called()
        routes.decision_policy.decide(candidate=SimpleNamespace(similarity=.8199), **kw)
        original.assert_called_once_with(candidate=None, **{**kw, "zone": "MISS"})
    assert routes.decision_policy.decide is original
    assert routes.candidate_conflict("Q", "q") == "case"


def test_fixed_verification_keeps_guards_and_policy_even_on_exception(routes):
    original = routes.decision_policy.decide
    with pytest.raises(RuntimeError):
        with live.strategy(routes, "verified_fixed"):
            assert routes.resolve_thresholds(base_t_low=.82, base_t_high=1., risk_score=1.) == (.82, 1.)
            assert routes.candidate_conflict("Q", "q") == "case"
            assert routes.decision_policy.decide is original
            raise RuntimeError("stop")
    assert routes.resolve_thresholds() == (.9, 1.)


def test_provider_attempts_share_one_limit_across_retry_and_fallback():
    budget = live.AttemptBudget(3)
    send = Mock(side_effect=[httpx.ReadTimeout("timeout"), httpx.Response(429),
                             httpx.Response(200, json={"usage": {"completion_tokens": 7}})])
    small, large = [live.CountedTransport(httpx.MockTransport(send), tier, budget)
                    for tier in ("small", "large")]
    request = httpx.Request("POST", "https://example.invalid")
    with pytest.raises(httpx.ReadTimeout):
        small.handle_request(request)
    assert small.handle_request(request).status_code == 429
    assert large.handle_request(request).status_code == 200
    with pytest.raises(RuntimeError, match="limit"):
        large.handle_request(request)
    assert send.call_count == 3
    assert budget.attempts[0]["error"] == "ReadTimeout"
    assert budget.attempts[-1]["tokens_out"] == 7
    assert [a["tier"] for a in budget.attempts] == ["small", "small", "large"]
    with pytest.raises(ValueError):
        live.AttemptBudget(201)


def test_only_warm_pass_inherits_cache_and_all_rows_can_be_graded(routes):
    comparison = live.plan(load_groups(ROOT / "eval/final_acceptance_pilot.json"), 1)
    routes.metrics_recorder.snapshot.return_value = {"failures": {}}
    indexes = []

    def respond(path, json):
        indexes.append(routes.cache_manager.index)
        return httpx.Response(200, request=httpx.Request("POST", "http://test" + path), json={
            "id": "request", "choices": [{"message": {"content": "answer"}}],
            "x_routecache": {"cache": "miss", "cost_usd": 0},
        })

    stream = io.StringIO()
    rows = live.collect(SimpleNamespace(post=respond), routes, comparison, live.AttemptBudget(1), stream)
    assert len(prepare_review(rows)) == len(stream.getvalue().splitlines()) == 27
    assert indexes[0] is indexes[3]
    assert len({id(index) for index in indexes}) == 8
    for mode in live.MODES:
        assert [r["id"] for r in rows if r["mode"] == mode] == [i["id"] for i in comparison["items"]]


def test_failed_pass_records_the_failure_and_stops(routes):
    comparison = live.plan(load_groups(ROOT / "eval/final_acceptance_pilot.json"), 1)
    stream = io.StringIO()
    client = Mock()
    client.post.return_value = httpx.Response(502, request=httpx.Request("POST", "http://test"))
    with pytest.raises(httpx.HTTPStatusError):
        live.collect(client, routes, comparison, live.AttemptBudget(1), stream)
    row = json.loads(stream.getvalue())
    assert row["status"] == 502 and row["error"] == "HTTPStatusError"
    assert row["correct"] is None and client.post.call_count == 1
