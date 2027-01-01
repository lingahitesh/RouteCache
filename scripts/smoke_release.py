"""Exercise real local startup/readiness and usage page in isolated storage. No generation calls."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path, help="new directory for isolated DB and results")
    a = ap.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from config.config import load_config
    cfg = load_config()
    # Only this process's paths change; router/tuner settings are retained.
    cfg.logging.db_path = str(out / "smoke.db")
    cfg.logging.json_log_path = str(out / "requests.jsonl")
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api import routes
    from app.db import connection
    try:
        with TestClient(app) as client:
            home = client.get("/")
            ready = client.get("/ready")
            metrics = client.get("/metrics").json()
            tuning = client.get("/v1/tuning/status").json() if cfg.tuning.mode == "auto" else {}
            guarded = cfg.tuning.mode != "auto" or (
                tuning.get("mode") == "auto" and not tuning["paused"]
                and tuning["review_metric"] == cfg.tuning.review_metric and tuning["canary"]["status"] == "ok")
            result = {"home_status": home.status_code, "usage_example": "/v1/chat/completions" in home.text,
                      "ready_status": ready.status_code, "ready": ready.json(),
                      "generation_calls": 0, "metrics": metrics, "tuning": tuning}
            (out / "smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in result.items() if k != "metrics"}, indent=2))
            return 0 if home.status_code == ready.status_code == 200 and result["usage_example"] and guarded else 1
    finally:
        if connection._conn is not None:
            connection._conn.close()
            connection._conn = None
        store = getattr(routes.tuner, "store", None)
        if store is not None and hasattr(store, "close"):
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())
