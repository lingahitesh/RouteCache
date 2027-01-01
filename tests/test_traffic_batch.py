import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prelabel_pairs as PL  # noqa: E402
import send_batch as SB  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [{"topic": "t", "seed": "What is inflation?", "same": ["Explain inflation", "Inflation meaning?"],
           "different": ["How is inflation measured?", "What causes inflation?"]},
          {"topic": "u", "seed": "What is DNA?", "same": ["Explain DNA", "DNA meaning?"], "different": ["What is RNA?", "What is a gene?"]}]


def pair(a, b, label=None):
    return {"query_a": a, "query_b": b, "label": label}


def test_prelabel_follows_the_group_structure():
    pairs = [pair("What is inflation?", "Explain  inflation"),            # harmless spacing is normalized; case is preserved
             pair("What is inflation?", "How is inflation measured?"),    # same vs near-miss -> different
             pair("How is inflation measured?", "What causes inflation?"),  # two near-misses -> left
             pair("What is inflation?", "What is DNA?"),                  # across groups -> left
             pair("What is inflation?", "Something not in the batch"),    # unknown -> left
             pair("What is DNA?", "Explain DNA", "different")]            # already labelled -> untouched
    s = PL.label_pairs(pairs, GROUPS)
    assert [p["label"] for p in pairs] == ["equivalent", "different", None, None, None, "different"]
    assert s == {"equivalent": 1, "different": 1, "left": 3, "already": 1}


def test_traffic_batch_file_is_well_formed():
    groups = json.loads((ROOT / "data" / "traffic_batch_01.json").read_text(encoding="utf-8"))
    texts = [q for g in groups for q in SB.queries_of(g)]
    assert len(groups) == 30 and len(texts) == 150 and len({t.lower() for t in texts}) == 150
    assert all(len(g["same"]) == 2 and len(g["different"]) == 2 for g in groups)


def test_send_batch_posts_each_query_and_survives_a_failed_one():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            q = body["messages"][0]["content"]
            seen.append(q)
            if "FAIL" in q:
                self.send_response(500); self.end_headers(); return
            out = json.dumps({"x_routecache": {"cache": "miss", "similarity": 0.5}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    assert SB.send(url, "hello", 5)["x_routecache"]["cache"] == "miss"
    try:
        SB.send(url, "FAIL this", 5)
        raised = False
    except Exception:
        raised = True
    srv.shutdown()
    assert raised and seen == ["hello", "FAIL this"]
