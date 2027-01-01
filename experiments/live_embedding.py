"""Matched, isolated RouteCache trials. Only the explicit live command permits provider traffic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from experiments.live_embedding_cases import SYSTEM, workload

ENCODER = Path("eval/results/semantic_ranking_01/encoder")
CURRENT = ContextVar("trial_request", default="unknown")
LIMIT = 500


def save(path, obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def read(path):
    return path.read_text(encoding="utf8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def identity():
    info=json.loads(read(Path("experiments/evidence/semantic_ranking_01/metrics.json")))
    expected=info["export"]["files"]
    if any(digest(ENCODER/k)!=v for k,v in expected.items()):
        raise ValueError("The experimental encoder has changed")
    return {str(k):digest(k) for k in [Path("config/config.yaml"),Path("data/router_model_v2.pkl"),
            Path("data/canary/semantic_dev.json"),Path("models/verifier_ft_deberta/model.safetensors"),
            ENCODER/"model.safetensors",Path("experiments/live_embedding_cases.py")]}


def trial(folder, arm, smoke):
    import httpx
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    from config.config import load_config
    from app.db import connection
    from app.adapters.adapters import ResponseDiskCache

    cfg=load_config()
    if connection._conn is not None or "app.api.routes" in sys.modules:
        raise RuntimeError("Run each arm in its own process")
    if not smoke and not all(os.getenv(cfg.models[t].api_key_env) for t in ("small","large")):
        raise RuntimeError("Missing provider credentials")
    manifest=json.loads(read(folder/"manifest.json"))
    if manifest["identity"]!=identity() or manifest["smoke"]!=smoke:
        raise ValueError("Inputs do not match the frozen plan")
    out=folder/arm
    out.mkdir(exist_ok=False)
    for name in ("requests","attempts"):
        (out/name).mkdir()
    lock=threading.Lock()
    attempts=[]
    stop=threading.Event()

    class Wire(httpx.BaseTransport):
        def __init__(self,tier):
            self.tier=tier
            self.inner=httpx.HTTPTransport(retries=0)

        def close(self):
            self.inner.close()

        def handle_request(self, request):
            if smoke or request.url.host!="api.groq.com" or request.url.path!="/openai/v1/chat/completions":
                raise RuntimeError("Unexpected provider call")
            with lock:
                if stop.is_set() or len(attempts)>=LIMIT:
                    stop.set()
                    raise RuntimeError("Attempt limit reached")
                messages=json.loads(request.content)["messages"]
                event=dict(attempt=len(attempts)+1,id=CURRENT.get(),tier=self.tier,
                           review=messages[0]["content"]!=SYSTEM,ts=time.time())
                attempts.append(event)
                save(out/"attempts"/f"{len(attempts):04}.json",event)
            try:
                response=self.inner.handle_request(request)
                event["status"]=response.status_code
                response.read()
                if response.is_success:
                    usage=response.json()["usage"]
                    event.update(input=usage["prompt_tokens"],output=usage["completion_tokens"])
                elif response.status_code in (401,403):
                    stop.set()
                return response
            except Exception as exc:
                event["error"]=type(exc).__name__
                if isinstance(exc,httpx.ConnectError):
                    stop.set()
                raise
            finally:
                with lock,(out/"outcomes.jsonl").open("a",encoding="utf8") as f:
                    f.write(json.dumps(event)+"\n")

    with ExitStack() as stack:
        stack.enter_context(patch.object(cfg.logging,"db_path",str((out/"isolated.db").resolve())))
        stack.enter_context(patch.object(cfg.logging,"json_log_path",str((out/"requests.jsonl").resolve())))
        from app.main import app
        from app.api import routes
        from app.embeddings.embedder import Embedder
        if arm=="retrained":
            stack.enter_context(patch("app.cache.cache_manager.Embedder",lambda:Embedder(str(ENCODER.resolve()))))
        for tier in ("small","large"):
            adapter=getattr(routes,tier+"_adapter").inner
            adapter.client.close()
            adapter.client=stack.enter_context(httpx.Client(base_url=cfg.models[tier].base_url,transport=Wire(tier)))
            adapter.disk_cache=ResponseDiskCache(out/"recordings")

        with TestClient(app) as client:
            client.get("/ready").raise_for_status()
            manager=routes.cache_manager
            router=routes.decision_policy.router
            router_encoder=router._embedder().__self__
            if routes._component_errors or manager.index.size or not router._is_trained:
                raise RuntimeError(f"Unhealthy or nonempty arm: {list(routes._component_errors)}")
            if router_encoder.model_name!=cfg.embedding.model_name or router_encoder is manager.embedder:
                raise RuntimeError("Router must use a separate original encoder")
            if routes.tuner.mode!=cfg.tuning.mode or routes.tuner.thresholds()!=(cfg.cache.t_low,cfg.cache.t_high):
                raise RuntimeError("Unexpected tuner initialization")
            expected=cfg.embedding.model_name if arm=="original" else str(ENCODER.resolve())
            if manager.embedder.model_name!=expected:
                raise RuntimeError("Unexpected retrieval encoder")
            db=connection.get_db().execute("pragma database_list").fetchone()[2]
            if Path(db).resolve()!=(out/"isolated.db").resolve():
                raise RuntimeError("Cache database is not isolated")
            probe="Embedding benchmark startup check"
            save(out/"start.json",dict(router_model=router_encoder.model_name,threshold=router.threshold,
                router_sha256=digest(router.model_path), retrieval=expected,tuner=routes.tuner.mode,
                thresholds=routes.tuner.thresholds(),empty=not manager.index.size,
                router_probe=hashlib.sha256(router_encoder.embed(probe).tobytes()).hexdigest(),
                cache_probe=hashlib.sha256(manager.embedder.embed(probe).tobytes()).hexdigest()))
            print(arm,"ready",routes.tuner.thresholds(),flush=True)
            if not smoke:
                def send(row):
                    token=CURRENT.set(row["id"])
                    try:
                        payload=dict(messages=[dict(role="system",content=SYSTEM),dict(role="user",content=row["query"])],
                                     temperature=0.0)
                        then=time.perf_counter()
                        resp=client.post("/v1/chat/completions",json=payload)
                        elapsed=(time.perf_counter()-then)*1000
                        resp.raise_for_status()
                        data=resp.json()
                        save(out/"requests"/(row["id"]+".json"),
                             dict(**row,answer=data["choices"][0]["message"]["content"],wall_ms=elapsed,
                                  request_id=data["id"],meta=data["x_routecache"]))
                    finally:
                        CURRENT.reset(token)

                rows=manifest["rows"]
                with ThreadPoolExecutor(max_workers=4) as pool:
                    for start in range(0,len(rows),4):
                        if stop.is_set():
                            raise RuntimeError("Provider unavailable or limit reached")
                        list(pool.map(send,rows[start:start+4]))
                        if (start+4)%40==0:
                            print(arm,start+4,"requests",len(attempts),"attempts",manager.index.size,
                                  "cached",routes.tuner.thresholds(),flush=True)
                manager.index.save(out/"cache.faiss")
            save(out/"end.json",dict(attempts=len(attempts),entries=manager.index.size,
                thresholds=routes.tuner.thresholds(),failures=routes.metrics_recorder.snapshot()["failures"]))
        routes.tuner.store.close()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("mode",choices=("smoke","live"))
    cli.add_argument("--arm",choices=("original","retrained"))
    args=cli.parse_args()
    os.environ.update(ROUTECACHE_REPLAY="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      OMP_NUM_THREADS="3",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="3",TOKENIZERS_PARALLELISM="false")
    logging.basicConfig(level=logging.ERROR)
    if args.arm:
        trial(args.out,args.arm,args.mode=="smoke")
        return
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"manifest.json",dict(rows=workload(),system=SYSTEM,smoke=args.mode=="smoke",
                                       identity=identity(),attempt_cap_per_arm=LIMIT))
    for arm in ("original","retrained"):
        subprocess.run([sys.executable,"-B","-u","-X","utf8","-m","experiments.live_embedding",
                        str(args.out),args.mode,"--arm",arm],check=True)
    starts=[json.loads(read(args.out/arm/"start.json")) for arm in ("original","retrained")]
    if starts[0]["router_probe"]!=starts[1]["router_probe"] or starts[0]["cache_probe"]==starts[1]["cache_probe"]:
        raise RuntimeError("Unexpected encoder fingerprints")
    print("Verified shared router features and distinct cache embeddings.")


if __name__=="__main__":
    main()
