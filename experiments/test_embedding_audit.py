from types import SimpleNamespace

import httpx
import pytest

from experiments import embedding_audit as study


def test_review_sampling_is_paired_blind_and_distinct():
    rows = [dict(group=i, kind=k, source=i, verdict="SAFE", hit=True)
            for i in range(340) for k in ("near", "free")]
    selected = study.sample(rows, 7)
    assert selected == study.sample(list(reversed(rows)), 7)
    assert len(selected) == len({source for _, _, source in selected}) == 300
    assert study.sample(rows + [dict(hit=False)], 7) == selected
    with pytest.raises(ValueError):
        study.sample(rows[:598], 7)


def test_sample_uses_retrieved_source_even_if_unexpected():
    row = dict(group=3, source=4, kind="changed", verdict="SAFE", hit=True)
    assert study.sample([row], 7, target=1) == [(3, "changed", 4)]
    with pytest.raises(ValueError):
        study.sample([dict(row, verdict="UNSAFE")], 7, target=1)


def test_budget_counts_all_attempts_and_holds_pending_cost(tmp_path, monkeypatch):
    (tmp_path/"attempts").mkdir()
    study.current.set(4)
    model = SimpleNamespace(name="test", price_in=1e-7, price_out=1e-6)
    def reserve(meter, text=study.SYSTEM):
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions",
                            json=dict(model="test", messages=[dict(content=text)], max_completion_tokens=100))
        return meter.reserve("small", model, req)
    meter = study.Budget(tmp_path)
    monkeypatch.setattr(study, "CAP", 2)
    a = reserve(meter)
    b = reserve(meter, "review")
    assert a["review"] is False and b["review"] is True
    assert meter.cost == pytest.approx(a["reserved"] + b["reserved"])
    meter.settle(a, model, httpx.Response(200, json={"usage": {"prompt_tokens": 5, "completion_tokens": 10}}))
    meter.settle(b, model, httpx.Response(429))
    assert meter.cost == pytest.approx(b["reserved"] + 5e-7 + 1e-5)
    with pytest.raises(RuntimeError):
        reserve(meter)
    monkeypatch.setattr(study, "CUTOFF", 0.00001)
    cheap = study.Budget(tmp_path)
    with pytest.raises(RuntimeError):
        reserve(cheap)
    assert cheap.used == 0


def test_probe_text_normalization():
    assert study.fingerprint("PUNE,  Maharashtra?") == study.fingerprint("Pune Maharashtra!")
    assert not study.payload("example")["x_routecache"]["bypass_cache"]
    assert study.payload("example", True)["x_routecache"]["bypass_cache"]
