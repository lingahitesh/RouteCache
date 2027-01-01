"""One shared Groq collection with separate, local-only MiniLM retrieval trials."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import threading
import unicodedata
from unittest.mock import patch

from experiments.live_embedding import ENCODER, save, identity, digest

SYSTEM = ("Answer the question in one short sentence or just the requested value. "
          "Include units if relevant. Use plain text, no markdown. Match the language of the question.")
CAP = 850
CUTOFF = .10
ARMS = ("original", "retrained")
TOPICS = Path(__file__).with_name("embedding_topics.txt")
current = ContextVar("question")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(q):
    text = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", q).casefold())
    return hashlib.sha256(text.encode()).hexdigest()


def design(out):
    prior = set()
    for path in Path("eval/results").glob("tuner_audit_*/prior_hashes.txt"):
        prior.update(path.read_text().splitlines())

    def visit(obj):
        if isinstance(obj, str):
            if 10 < len(obj) < 300:
                prior.add(fingerprint(obj))
        elif isinstance(obj, list):
            for item in obj:
                visit(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item)

    for path in [*Path("eval/results").glob("tuner_audit_*/queue_*.json"),
                 *Path("eval/results").glob("live_embedding_*/manifest.json"),
                 *Path("data").glob("*.json"), *Path("data/pairs").rglob("*.json"),
                 Path("data/canary/semantic_dev.json"), Path("eval/holdout_v1.json")]:
        if path.is_file():
            visit(load(path))
    groups = []
    seen = set()
    rng = random.Random(23013)
    for family, line in enumerate(TOPICS.read_text(encoding="utf8").splitlines(), 1):
        topics, *templates = line.split("|")
        assert len(templates) == 4
        for topic in topics.split(";"):
            forms = [f.format(topic) for f in templates]
            keys = {fingerprint(q) for q in forms}
            if len(keys) != 4 or keys & (prior | seen):
                continue
            seen.update(keys)
            if rng.randrange(2):
                forms[0], forms[1] = forms[1], forms[0]
            groups.append(dict(family=family, seed=forms[0], near=forms[1], free=forms[2], changed=forms[3]))
    rng.shuffle(groups)
    if len(groups) < 410:
        raise ValueError(f"Insufficient fresh groups: {len(groups)}")
    out.mkdir(exist_ok=False, parents=True)
    save(out/"manifest.json", dict(system=SYSTEM, cap=CAP, cutoff=CUTOFF, identity=identity(),
         topics=digest(TOPICS), prior=len(prior), groups=groups, sample_seed=72941))
    print(len(groups), "fresh groups", len(prior), "prior fingerprints")


def plan(out):
    m = load(out/"manifest.json")
    if (m["identity"] != identity() or m["system"] != SYSTEM or m["topics"] != digest(TOPICS)
            or m["cap"] != CAP or m["cutoff"] != CUTOFF):
        raise ValueError("Changed experiment inputs")
    return m


def payload(text, seed=False):
    return dict(x_routecache=dict(bypass_cache=seed), temperature=0.0,
                messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)])


class Budget:
    def __init__(self, folder):
        self.folder = folder
        self.lock = threading.Lock()
        self.used = 0
        self.cost = 0.0
        self.closed = False

    def reserve(self, tier, model, request):
        body = json.loads(request.content)
        if (request.url.host != "api.groq.com" or request.url.path != "/openai/v1/chat/completions"
                or request.url.scheme != "https" or body["model"] != model.name):
            raise RuntimeError("Unexpected provider request")
        # Hold full output allowance and conservative input allowance until usage arrives.
        amount = ((len(request.content) + 1024) * model.price_in
                  + body["max_completion_tokens"] * model.price_out)
        with self.lock:
            if self.closed or self.used >= CAP or self.cost + amount > CUTOFF:
                self.closed = True
                raise RuntimeError("Trial budget exhausted")
            event = dict(attempt=self.used+1, group=current.get(), tier=tier,
                         review=body["messages"][0]["content"] != SYSTEM, reserved=amount)
            save(self.folder/"attempts"/f"{self.used+1:04}.json", event)
            self.used += 1
            self.cost += amount
        return event

    def settle(self, event, model, response):
        with self.lock:
            cost = event["reserved"]
            if response is not None:
                event["status"] = response.status_code
                if response.is_success:
                    usage = response.json()["usage"]
                    event.update(tokens_in=usage["prompt_tokens"], tokens_out=usage["completion_tokens"])
                    cost = event["tokens_in"] * model.price_in + event["tokens_out"] * model.price_out
                elif response.status_code in (401, 403):
                    self.closed = True
            else:
                self.closed = True
            self.cost += cost - event["reserved"]
            event["cost"] = cost
            with (self.folder/"outcomes.jsonl").open("a", encoding="utf8") as log:
                log.write(json.dumps(event) + "\n")


def setup(stack, folder, arm):
    from config.config import load_config
    from app.db import connection
    from app.embeddings.embedder import Embedder
    if connection._conn is not None or "app.api.routes" in sys.modules:
        raise RuntimeError("Use a new process")
    cfg = load_config()
    stack.enter_context(patch.object(cfg.logging, "db_path", str((folder/"isolated.db").resolve())))
    stack.enter_context(patch.object(cfg.logging, "json_log_path", str((folder/"requests.jsonl").resolve())))
    if arm == "retrained":
        stack.enter_context(patch("app.cache.cache_manager.Embedder", lambda: Embedder(str(ENCODER.resolve()))))
    from app.main import app
    from app.api import routes
    for adapter in (routes.small_adapter, routes.large_adapter):
        adapter.inner.client.close()
    return app, routes, cfg


def startup(stack, app, routes, cfg, folder, arm):
    from app.db import connection
    from fastapi.testclient import TestClient
    client = stack.enter_context(TestClient(app))
    client.get("/ready").raise_for_status()
    manager = routes.cache_manager
    router = routes.decision_policy.router
    db = Path(connection.get_db().execute("pragma database_list").fetchone()[2])
    expected = str(ENCODER.resolve()) if arm == "retrained" else cfg.embedding.model_name
    if (db.resolve() != (folder/"isolated.db").resolve() or routes._component_errors
            or not router._is_trained or router._embedder().__self__.model_name != cfg.embedding.model_name
            or manager.embedder.model_name != expected or router.threshold != cfg.router.threshold
            or routes.tuner.mode != cfg.tuning.mode
            or routes.tuner.thresholds() != (cfg.cache.t_low, cfg.cache.t_high)):
        raise RuntimeError("Isolation or configuration mismatch")
    save(folder/"start.json", dict(router=digest(router.model_path), threshold=router.threshold,
        mode=routes.tuner.mode, thresholds=routes.tuner.thresholds(), entries=manager.index.size,
        encoder=expected))
    return client


def collect(out):
    import httpx
    from app.adapters.adapters import ResponseDiskCache
    groups = plan(out)["groups"]
    folder = out/"live"
    folder.mkdir(exist_ok=False)
    (folder/"attempts").mkdir()
    (folder/"answers").mkdir()
    budget = Budget(folder)

    class Meter(httpx.HTTPTransport):
        def __init__(self, tier):
            super().__init__(retries=0)
            self.tier = tier

        def handle_request(self, request):
            model = cfg.models[self.tier]
            event = budget.reserve(self.tier, model, request)
            response = None
            try:
                response = super().handle_request(request)
                response.read()
                return response
            finally:
                budget.settle(event, model, response)

    with ExitStack() as stack:
        app, routes, cfg = setup(stack, folder, "live")
        for tier in ("small", "large"):
            adapter = getattr(routes, tier+"_adapter").inner
            model = cfg.models[tier]
            if not os.getenv(model.api_key_env):
                raise RuntimeError("Missing provider key")
            adapter.client = stack.enter_context(httpx.Client(base_url=model.base_url, transport=Meter(tier)))
            adapter.disk_cache = ResponseDiskCache(folder/"recordings")
        client = startup(stack, app, routes, cfg, folder, "live")
        if routes.cache_manager.index.size:
            raise RuntimeError("Seed index not empty")

        def generate(i):
            current.set(i)
            response = client.post("/v1/chat/completions", json=payload(groups[i]["seed"], True))
            if not response.is_success and budget.closed:
                return
            response.raise_for_status()
            row = response.json()
            assert row["x_routecache"]["cache"] == "miss"
            save(folder/"answers"/f"{i:04}.json", row)

        with ThreadPoolExecutor(max_workers=4) as pool:
            for pos in range(0, len(groups), 4):
                if budget.closed or budget.used + 8 > CAP:
                    break
                list(pool.map(generate, range(pos, min(pos+4, len(groups)))))
                if pos % 40 == 0:
                    print(pos+4, "sources", budget.used, "attempts", round(budget.cost, 6),
                          "USD", routes.cache_manager.index.size, "admitted", flush=True)
        result = dict(attempts=budget.used, cost=budget.cost, closed=budget.closed,
                      answers=len(list((folder/"answers").glob("*.json"))),
                      admitted=routes.cache_manager.index.size, thresholds=routes.tuner.thresholds(),
                      failures=routes.metrics_recorder.snapshot()["failures"])
        save(folder/"end.json", result)
        print(result)
    routes.tuner.store.close()


def sources(out, groups):
    folder = out/"live"
    end = load(folder/"end.json")
    events = [json.loads(line) for line in (folder/"outcomes.jsonl").read_text().splitlines()]
    assert len(events) == end["attempts"] <= CAP
    assert sorted(e["attempt"] for e in events) == list(range(1, len(events)+1))
    assert abs(sum(e["cost"] for e in events)-end["cost"]) < 1e-8 and end["cost"] <= CUTOFF
    live = {e["group"] for e in events if not e["review"] and e.get("status") == 200}
    answers = {int(p.stem): load(p)["choices"][0]["message"]["content"]
               for p in (folder/"answers").glob("*.json")}
    assert answers.keys() <= live and len(answers) == end["answers"]
    db = (folder/"isolated.db").resolve().as_uri() + "?mode=ro"
    by_text = {g["seed"]: i for i,g in enumerate(groups)}
    with closing(sqlite3.connect(db, uri=True)) as conn:
        entries = {by_text[q]: (k, text) for k, q, text in
                   conn.execute("select id, query, answer from cache_entries")}
    assert len(entries) == end["admitted"] and all(answers[i] == text for i, (_, text) in entries.items())
    return answers, entries


def probe(out, arm):
    from fastapi import HTTPException
    assert arm in ARMS
    manifest = plan(out)
    groups = manifest["groups"]
    answers, entries = sources(out, groups)
    folder = out/arm
    folder.mkdir(exist_ok=False)
    source = (out/"live"/"isolated.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source, uri=True)) as db:
        with closing(sqlite3.connect(folder/"isolated.db")) as dest:
            db.backup(dest)
    by_text = {g["seed"]: i for i,g in enumerate(groups)}
    schedule = [(i,k) for i in sorted(answers) for k in ("near", "free", "changed")]
    random.Random(manifest["sample_seed"]).shuffle(schedule)

    def no_generation(*args, **kwargs):
        raise HTTPException(status_code=409, detail="probe_miss")

    with ExitStack() as stack:
        app, routes, cfg = setup(stack, folder, arm)
        stack.enter_context(patch.object(routes, "call_provider", no_generation))
        client = startup(stack, app, routes, cfg, folder, arm)
        manager = routes.cache_manager
        assert manager.index.size == len(entries)
        manager.index.save(folder/"cache.faiss")
        lookup, decide = manager.lookup, routes.decision_policy.decide

        def track_lookup(text, context):
            result = lookup(text, context)
            c = result[0]
            if c:
                source_id = by_text[c.query]
                assert entries[source_id] == (c.entry_id, c.answer)
                current.get().update(source=source_id, entry=c.entry_id, similarity=float(c.similarity),
                    guard=routes.candidate_conflict(text, c.query) or routes.reuse_issue(text, c, context.system_prompt))
            return result

        def track_decide(**kw):
            trace = decide(**kw)
            v = trace.verifier_result
            current.get().update(action=trace.action.value, low=kw["effective_t_low"], high=kw["effective_t_high"],
                verdict=v.verdict if v else None, score=v.score if v else None, router=trace.router_score)
            return trace

        def send(job):
            i, kind = job
            text = groups[i][kind]
            record = dict(group=i, kind=kind, source=None, hit=False)
            current.set(record)
            resp = client.post("/v1/chat/completions", json=payload(text))
            row = resp.json()
            if resp.status_code == 200:
                j = record["source"]
                assert row["x_routecache"]["cache"] == "verified_hit"
                assert record["action"] == "serve" and record["verdict"] == "SAFE"
                assert fingerprint(text) != fingerprint(groups[j]["seed"])
                assert row["choices"][0]["message"]["content"] == answers[j]
                record.update(hit=True)
            elif resp.status_code != 409 or row.get("detail") != "probe_miss":
                raise RuntimeError(f"Unexpected local response {resp.status_code}")
            return record

        stack.enter_context(patch.object(manager, "lookup", track_lookup))
        stack.enter_context(patch.object(routes.decision_policy, "decide", track_decide))
        records = []
        with (folder/"decisions.jsonl").open("x", encoding="utf8") as log, ThreadPoolExecutor(3) as pool:
            for pos in range(0, len(schedule), 30):
                for r in pool.map(send, schedule[pos:pos+30]):
                    log.write(json.dumps(r, allow_nan=False)+"\n")
                    records.append(r)
                log.flush()
                if pos % 150 == 0:
                    print(arm, len(records), "probes", len({r["source"] for r in records if r["hit"]}),
                          "unique hits", flush=True)
        assert manager.index.size == len(entries)
        result = dict(probes=len(records), hits=sum(r["hit"] for r in records),
                      distinct=len({r["source"] for r in records if r["hit"]}),
                      thresholds=routes.tuner.thresholds(), failures=routes.metrics_recorder.snapshot()["failures"])
        save(folder/"end.json", result)
        print(arm, result)
    routes.tuner.store.close()


def sample(rows, seed, target=300):
    """Shared random priorities, one verified hit per distinct returned source."""
    def priority(*parts):
        return hashlib.sha256(repr((seed, *parts)).encode()).digest()
    candidates = {}
    for r in rows:
        if r["hit"]:
            if r["source"] is None or r["verdict"] != "SAFE":
                raise ValueError("Expected a verified hit")
            candidates.setdefault(r["source"], []).append(r)
    if len(candidates) < target:
        raise ValueError(f"Only {len(candidates)} sources for target {target}")
    result = []
    for src in sorted(candidates, key=lambda s: priority("source", s))[:target]:
        choice = min(candidates[src], key=lambda r: priority("probe", src, r["group"], r["kind"]))
        result.append((choice["group"], choice["kind"], src))
    return result


def export(out):
    from collections import Counter
    m = plan(out)
    groups = m["groups"]
    answers, entries = sources(out, groups)
    memberships, stats = {}, {}
    full = {}
    for arm in ARMS:
        folder = out/arm
        init = load(folder/"start.json")
        baseline = load(out/"live"/"start.json")
        assert all(init[k] == baseline[k] for k in ("router", "threshold", "mode", "thresholds"))
        assert init["entries"] == len(entries)
        end = load(folder/"end.json")
        rows = [json.loads(line) for line in (folder/"decisions.jsonl").read_text().splitlines()]
        assert len(rows) == end["probes"] == len(answers)*3
        assert {(r["group"], r["kind"]) for r in rows} == {
            (i, k) for i in answers for k in ("near", "free", "changed")}
        assert all(r["source"] in entries and "action" in r for r in rows)
        stats[arm] = dict(**end, by_kind=dict(Counter(r["kind"] for r in rows if r["hit"])),
                          index_sha256=digest(folder/"cache.faiss"))
        full[arm] = {(r["group"],r["kind"],r["source"]) for r in rows if r["hit"]}
        for key in sample(rows, m["sample_seed"]):
            memberships.setdefault(key, []).append(arm)

    assert stats["original"]["index_sha256"] != stats["retrained"]["index_sha256"]
    # Keep potential false hits for inspection, outside each random sample unless drawn.
    for key in full["original"] | full["retrained"]:
        if key[1] == "changed" or key[0] != key[2]:
            memberships.setdefault(key, [])
    keys = sorted(memberships)
    random.Random(m["sample_seed"]+1).shuffle(keys)
    blind, private = [], {}
    for n, (i,k,j) in enumerate(keys,1):
        review_id = f"M{n:03d}"
        blind.append(dict(review_id=review_id, query_a=groups[i][k], query_b=groups[j]["seed"],
                          cached_answer=answers[j], label=None, answer_level_verdict=None, notes=""))
        private[review_id] = dict(group=i, kind=k, source=j, sampled_for=memberships[i,k,j],
                                 served_by=[arm for arm in ARMS if (i,k,j) in full[arm]])
    target = Path("data/pairs") / out.name
    target.mkdir(exist_ok=False)
    save(out/"review_index.json", private)
    save(target/"review.json", blind)
    info = dict(collection=load(out/"live"/"end.json"), results=stats, reviews=len(blind),
                shared_sample=sum(len(v)==2 for v in memberships.values()),
                supplemental=sum(not v for v in memberships.values()),
                shared_hits=len(full["original"] & full["retrained"]),
                review_sha256=digest(target/"review.json"))
    save(out/"summary.json", info)
    print(info)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=["design", "collect", *ARMS, "export"])
    args = parser.parse_args()
    os.environ.update(ROUTECACHE_REPLAY="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    if args.stage in ARMS:
        probe(args.out, args.stage)
    else:
        {"design": design, "collect": collect, "export": export}[args.stage](args.out)
