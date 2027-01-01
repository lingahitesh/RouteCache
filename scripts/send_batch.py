"""
Send a batch of related queries to the running RouteCache server, one after another, so the log gets (new query, cached query) pairs.

    python scripts/send_batch.py                       # data/traffic_batch_01.json against http://127.0.0.1:8000
    python scripts/send_batch.py --limit 5             # try the first 5 groups only

Each group is sent seed first, then its paraphrases, then its near-miss questions. Stop it with Ctrl+C at any time; groups already
sent stay in the log. Misses call a real model, so a full batch (150 queries) makes up to about 100 model calls.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path


def queries_of(group: dict) -> list[str]:
    return [group["seed"], *group["same"], *group["different"]]


def send(url: str, query: str, timeout: float) -> dict:
    body = json.dumps({"model": "auto", "messages": [{"role": "user", "content": query}]}).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default="data/traffic_batch_01.json")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds per request (the first verifier call is slow)")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    ap.add_argument("--limit", type=int, help="only the first N groups")
    a = ap.parse_args()
    groups = json.loads(Path(a.file).read_text(encoding="utf-8-sig"))[: a.limit]
    sent = failed = hits = 0
    for g in groups:
        print(f"\n[{g['topic']}]")
        for q in queries_of(g):
            try:
                x = send(a.url, q, a.timeout).get("x_routecache", {})
            except Exception as exc:                                     # keep going: one failed request must not lose the batch
                failed += 1
                print(f"  FAILED  {q}  ({type(exc).__name__}: {exc})")
                continue
            sent += 1
            hits += x.get("cache") in ("hit", "verified_hit")
            print(f"  {str(x.get('cache')):12} sim={x.get('similarity')}  conflict={x.get('candidate_conflict')}  {q}")
            time.sleep(a.delay)
    print(f"\nsent {sent}, failed {failed}, cache hits {hits}")
    print("Next: python scripts/mine_pairs.py export, then python scripts/prelabel_pairs.py")
    return 0 if sent else 1


if __name__ == "__main__":
    sys.exit(main())
