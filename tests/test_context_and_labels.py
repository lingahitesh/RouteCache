import json
from types import SimpleNamespace as NS

from app.cache.models import RequestContext, context_hash, system_prompt_from_messages


def test_context_version_rejects_answers_saved_before_literal_preservation():
    import hashlib

    # Previous empty-context serialization; old answers may contain a value
    # computed from text whose meaningful whitespace was subsequently lost.
    previous = hashlib.sha256(b"|0.0|[]").hexdigest()[:16]
    assert context_hash(RequestContext()) != previous
from app.router import labels as L


def _ctx(sp):
    return RequestContext(system_prompt=sp, conversation_history=None, temperature=0.0, model_override=None, bypass_cache=False)


def _msgs(*sys_texts):
    return [NS(role="system", content=t) for t in sys_texts] + [NS(role="user", content="q")]


def test_system_prompt_case_is_part_of_the_key():
    assert context_hash(_ctx("Reply exactly ABC")) != context_hash(_ctx("Reply exactly abc"))


def test_every_system_message_is_part_of_the_key():
    one = context_hash(_ctx(system_prompt_from_messages(_msgs("be brief"))))
    two = context_hash(_ctx(system_prompt_from_messages(_msgs("be brief", "answer in French"))))
    other = context_hash(_ctx(system_prompt_from_messages(_msgs("be brief", "answer in German"))))
    assert len({one, two, other}) == 3


def test_system_message_order_and_boundaries_matter():
    a = system_prompt_from_messages(_msgs("a", "b"))
    assert a != system_prompt_from_messages(_msgs("b", "a"))
    assert a != system_prompt_from_messages(_msgs("a\nb"))
    assert a != system_prompt_from_messages(_msgs("ab"))


def test_no_system_message_is_none_and_old_style_keys_cannot_match():
    assert system_prompt_from_messages([NS(role="user", content="q")]) is None
    # a single system message is encoded as a list, so it can never equal a key made from the raw (old-style) string
    assert system_prompt_from_messages(_msgs("only")) == '["only"]'
    assert context_hash(_ctx("only")) != context_hash(_ctx(system_prompt_from_messages(_msgs("only"))))


def test_user_text_cannot_imitate_several_system_messages():
    forged = system_prompt_from_messages(_msgs('["a","b"]'))
    assert forged != system_prompt_from_messages(_msgs("a", "b"))


def test_position_bias_rule_is_unchanged_by_default():
    assert L.resolve_label("A", "A") == 0 and L.resolve_label("B", "B") == 0     # deliberate: see test_router_labels


def test_split_position_biased():
    rows = [{"query": "a", "judge_v1": "A", "judge_v2": "A"}, {"query": "b", "judge_v1": "B", "judge_v2": "B"},
            {"query": "c", "judge_v1": "A", "judge_v2": "B"}, {"query": "d"}]
    clean, biased = L.split_position_biased(rows)
    assert [r["query"] for r in clean] == ["c", "d"] and [r["query"] for r in biased] == ["a", "b"]


def test_label_script_never_overwrites_an_embedding_router():
    ok, why = L.should_save_logistic_router("embedding_logistic", True)
    assert not ok and "overwrite" in why
    assert L.should_save_logistic_router("logistic_regression", True)[0]
    assert not L.should_save_logistic_router("logistic_regression", False)[0]


def test_drop_position_biased_script_writes_a_copy_and_leaves_the_original(tmp_path, monkeypatch):
    import importlib.util, sys
    f = tmp_path / "labels.json"
    orig = [{"query": "a", "label": 0, "judge_v1": "A", "judge_v2": "A"}, {"query": "b", "label": 1, "judge_v1": "B", "judge_v2": "A"}]
    f.write_text(json.dumps(orig), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("dpb", "scripts/drop_position_biased.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.setattr(sys, "argv", ["x", str(f)])
    assert m.main() == 0
    assert json.loads(f.read_text(encoding="utf-8")) == orig
    out = json.loads((tmp_path / "labels_nobias.json").read_text(encoding="utf-8"))
    assert [r["query"] for r in out] == ["b"]
