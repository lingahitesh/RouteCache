"""Write a separate label file excluding same-position votes across both answer orders.

Compare the original and filtered sets with scripts/router_experiment.py.
The training script can overwrite the active router artifact if its gate passes.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.router.labels import split_position_biased  # noqa: E402


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data" / "router_labels_v2.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    clean, biased = split_position_biased(rows)
    n_small = sum(1 for r in biased if r.get("label") == 0)
    n_large = sum(1 for r in clean if r.get("label") == 1)
    print(f"{len(rows)} labels: {len(biased)} position-biased ({n_small} labelled small), {len(clean)} kept "
          f"({n_large} large-needed, {len(clean) - n_large} small-ok)")
    out = path.with_name(path.stem + "_nobias.json")
    out.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}. {path.name} was not changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
