"""Select an unverified similarity baseline on development data only."""
import argparse
from pathlib import Path

from score_candidates import ROOT, save
from eval.finalization import fingerprint, read_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    args = ap.parse_args()
    import numpy as np
    from app.embeddings.embedder import Embedder
    from app.tuning.optimizer import wilson_bounds
    from app.risk.parity import normalize_query
    data = ROOT / "data/pairs/from_groups.json"
    rows = read_json(data)
    texts = sorted({normalize_query(r[k]) for r in rows for k in ("query_a","query_b")})
    embedder = Embedder()
    vectors = dict(zip(texts, embedder.embed_batch(texts), strict=True))
    sim = np.array([vectors[normalize_query(r["query_a"])] @ vectors[normalize_query(r["query_b"])] for r in rows])
    y = np.array([r["label"]=="equivalent" for r in rows])
    assert set(r["label"] for r in rows)=={"equivalent","different"} and np.isfinite(sim).all()
    def metric(x,y,t):
        keep = x >= t
        tp = int((keep & y).sum())
        n = int(keep.sum())
        return dict(threshold=t, accepted=n, wrong=n-tp, recall=tp/int(y.sum()),
                    f1=2*tp/(n+int(y.sum())), wrong_upper=wilson_bounds((n-tp)/n,n,1.645)[1] if n else None)
    grid = [metric(sim,y,t/100) for t in range(50,101)]
    best = max(grid,key=lambda m:(m["f1"],m["threshold"]))
    safe = [m for m in grid if m["accepted"] >=20 and m["wrong_upper"]<=0.02]
    result = {"development_sha256":fingerprint(data), "development_n":len(rows),
              "development_grid":grid, "max_f1":best, "eligible_2pct":safe}
    rows = read_json(args.study/"scored.json")
    for name in ("pilot","adversarial","hinglish"):
        sample = [r for r in rows if r["dataset"]==name]
        result[name]=metric(np.array([r["sim"] for r in sample]),np.array(
            [r["label"]=="equivalent" for r in sample]),best["threshold"])
    save(args.study/"similarity_baseline.json",result)
    print("Dev selection:",best,"thresholds meeting descriptive ceiling:",len(safe))


if __name__=="__main__":
    main()
