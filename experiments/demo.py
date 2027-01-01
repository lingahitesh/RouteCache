"""Run isolated FastAPI requests with exact keys and in-process fixture providers."""
import random
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

from collect import digest, read, record


def questions(cfg):
    """One seed, paraphrase, contrast and exact repeat per template instance."""
    out = []
    for i in range(cfg["demo_groups"]):
        a, b = 31+i*3, i+5
        letter = chr(65+i%26)
        examples = [
            (f"The Aruna warehouse has {a} boxes with {b} pins in each. How many pins in total?",
             f"How many pins are there across {a} boxes of {b} pins in Aruna warehouse?",
             f"The Aruna warehouse has {a} boxes with {b+1} pins in each. How many pins in total?",
             a*b, a*(b+1)),
            (f"Does the letter {letter} in parcel tag {a} use uppercase? Reply yes or no.",
             f"Is {letter} uppercase on parcel tag {a}? Reply yes or no.",
             f"Does the letter {letter.lower()} in parcel tag {a} use uppercase? Reply yes or no.",
             "yes", "no"),
            (f"Find the sum of {a} and {b} in the Lotus ledger.",
             f"In the Lotus ledger, find the sum of {a} and {b}.",
             f"Find the difference of {a} and {b} in the Lotus ledger.",
             a+b, a-b),
            (f"What does print(max([{a}, {b}])) output in Python?",
             f"In Python what is printed by print(max([{a}, {b}]))?",
             f"What does print(min([{a}, {b}])) output in Python?",a,b),
        ]
        seed, same, near, key, other = examples[i%len(examples)]
        for kind,text,answer in (("seed",seed,key),("same",same,key),("contrast",near,other),("repeat",seed,key)):
            out.append(dict(group=i,kind=kind,query=text,key=str(answer)))
    return out


def exercise(cfg, out):
    from config.config import load_config
    from eval.fixed_policy import freeze_thresholds
    conf = load_config()
    with ExitStack() as stack:
        freeze_thresholds(stack, conf)
        stack.enter_context(patch.object(conf.logging, "db_path", str(out/"isolated.db")))
        stack.enter_context(patch.object(conf.logging, "json_log_path", str(out/"requests.jsonl")))
        return _exercise(cfg, out, conf)


def _exercise(cfg, out, conf):
    from app.adapters import adapters
    from app.risk.parity import normalize_query
    from fastapi.testclient import TestClient
    from app.cache.faiss_index import FaissIndex
    from app.cache.models import context_hash
    from app.decision.base import Action, DecisionTrace
    from app.decision.fixed_rule import FixedRulePolicy

    items=questions(cfg)
    tuned = read(cfg["development_baseline"])["max_f1"]["threshold"]
    keys={normalize_query(q["query"]):q for q in items if q["kind"]!="repeat"}
    if len(keys)!=3*cfg["demo_groups"]:
        raise ValueError("Fixture queries collide")
    record(out/"workload.json",items)
    calls=[]
    class Fixture:
        def __init__(self,model):
            self.name=model.name

        def call(self,messages,temperature=0):
            q=normalize_query(messages[-1]["content"])
            calls.append(self.name)
            return adapters.ProviderResponse(text=keys[q]["key"],tokens_in=0,tokens_out=0,
                                             cost_usd=0,latency_ms=0,model_name=self.name)

    # Construct only local fixtures, before the API module binds its adapters.
    with patch.object(adapters,"GroqAdapter",Fixture):
        from app.main import app
        from app.api import routes
    if not all(isinstance(a.inner,Fixture) for a in [routes.small_adapter,routes.large_adapter]):
        raise RuntimeError("Non-fixture adapter detected")
    if routes.config.logging.db_path!=str(out/"isolated.db") or routes._runtime_initialized:
        raise RuntimeError("Run the experiment in its own process")
    from app.db import connection
    rows=[]
    rng=random.Random(cfg["seed"])
    try:
        with TestClient(app) as client:
            if client.get("/ready").status_code!=200:
                raise RuntimeError("Local models not ready. Check the embedding cache and verifier weights.")
            health=client.get("/health").json()
            assert client.post("/v1/chat/completions",json={"messages":[]}).status_code==422
            assert client.post("/v1/chat/completions",json={"messages":[{"role":"user","content":"hi"}],
                        "stream":True}).status_code==422
            policy=routes.decision_policy
            original=policy.decide

            def simple(**kw):
                candidate=kw["candidate"]
                if candidate is not None:
                    if arm in ("exact", "exact_top1"):
                        accept=kw["router_features"].raw_query==candidate.query
                    else:
                        cutoff = tuned if arm=="tuned" else conf.cache.t_low
                        accept=candidate.similarity>=cutoff
                    if accept:
                        return DecisionTrace(Action.SERVE,kw["zone"],candidate.similarity,kw["risk_score"])
                return original(**{**kw,"candidate":None,"zone":"MISS"})

            # Preserve case even when two texts have identical embeddings.
            exact_ids = {}
            store_entry = routes.cache_manager.store

            def remember(query, answer, context, *args, **kwargs):
                entry = store_entry(query, answer, context, *args, **kwargs)
                exact_ids[(query, context_hash(context))] = entry
                return entry

            def exact_lookup(query, context):
                entry = exact_ids.get((query, context_hash(context)))
                if entry is None:
                    return None, 0., 0.
                item = routes.cache_manager.metadata.get_by_ids([entry])[entry]
                item.similarity = 1.
                return item, 0., 0.

            arms=["full","always_small","always_large","random","exact","exact_top1","unverified",
                  "verified_fixed","router_only","fixed_rule","tuned"]
            # Only IDs added to the fresh, per-arm index are eligible for retrieval.
            for arm in arms:
                before=len(calls)
                routes.cache_manager.index=FaissIndex(conf.embedding.dimension)
                with ExitStack() as stack:
                    if arm=="exact":
                        stack.enter_context(patch.object(routes.cache_manager,"lookup",exact_lookup))
                        stack.enter_context(patch.object(routes.cache_manager,"store",remember))
                    if arm in ("exact","exact_top1","unverified","tuned"):
                        stack.enter_context(patch.object(policy,"decide",simple))
                        if arm in ("unverified","tuned"):
                            stack.enter_context(patch.object(routes,"candidate_conflict",lambda *a:None))
                    if arm=="verified_fixed":
                        stack.enter_context(patch.object(routes,"resolve_thresholds",
                            lambda **kw:(kw["base_t_low"],kw["base_t_high"])))
                    if arm=="fixed_rule":
                        stack.enter_context(patch.object(policy,"decide",
                            lambda **kw:FixedRulePolicy.decide(policy,**kw)))
                    for q in items:
                        opts={}
                        if arm.startswith("always_"):
                            opts["force_model"]=arm[7:]
                        elif arm=="random":
                            opts["force_model"]=rng.choice(["small","large"])
                        elif arm=="router_only":
                            opts["bypass_cache"]=True
                        payload={"model":"auto","temperature":0,"x_routecache":opts,
                                 "messages":[{"role":"system","content":"Return only the result."},
                                             {"role":"user","content":q["query"]}]}
                        t=perf_counter()
                        resp=client.post("/v1/chat/completions",json=payload)
                        ms=(perf_counter()-t)*1000
                        resp.raise_for_status()
                        data=resp.json()
                        assert data["object"]=="chat.completion" and data["choices"][0]["message"]["role"]=="assistant"
                        meta=data["x_routecache"]
                        answer=data["choices"][0]["message"]["content"]
                        hit=meta["cache"] in ("hit","verified_hit")
                        src=keys[meta["candidate_query"]] if hit else None
                        incompatible=hit and (src["group"]!=q["group"] or
                            (src["kind"]=="contrast") != (q["kind"]=="contrast"))
                        rows.append(dict(arm=arm, group=q["group"],kind=q["kind"],
                            hit=hit, incompatible=incompatible, correct=answer==q["key"],
                            route=meta["route"],cache=meta["cache"],conflict=meta["candidate_conflict"],
                            similarity=meta["similarity"],verified=meta["verifier"]["verdict"],
                            client_ms=round(ms,3),verify_ms=meta["latency_ms"]["verify"]))
                hits=sum(r["hit"] for r in rows if r["arm"]==arm)
                assert len(calls)-before+hits==len(items)
                print(arm, hits, "hits,", len(calls)-before, "fixture calls",flush=True)
            if client.get("/metrics").json()["failures"]:
                raise RuntimeError("Component fallback occurred during the API test")
            record(out/"demo.json",dict(rows=rows,provider_calls=0,fixture_calls=len(calls),
                experiment=digest("experiments/config.json"),settings=digest("config/config.yaml"),
                workload=digest(out/"workload.json"), tuned=tuned,
                cost_proxy={k: read(cfg["prices"])[k]["mean_usd"] for k in ("small","large")},
                ready=health["status"], tuning=conf.tuning.mode,
                scope="In-process FastAPI with deterministic providers. No model generation."))
    finally:
        if connection._conn is not None:
            connection._conn.close()
            connection._conn=None
        store=getattr(routes.tuner,"store",None)
        if hasattr(store,"close"):
            store.close()
