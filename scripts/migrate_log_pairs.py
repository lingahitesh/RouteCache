"""Migrate legacy log pairs in place, preserving exact originals beside them."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.pair_schema import migrate_log_pair


def migrate(path):
    raw = path.read_bytes()
    old = json.loads(raw.decode("utf-8-sig"))
    new = [migrate_log_pair(p) for p in old]
    count = sum(a != b for a, b in zip(old, new))
    if count:
        digest = hashlib.sha256(raw).hexdigest()
        backup = path.with_name(path.name + ".legacy-" + digest[:12] + ".backup")
        if backup.exists():
            if backup.read_bytes() != raw:
                raise ValueError("Existing backup does not match input")
        else:
            with backup.open("xb") as stream:
                stream.write(raw)
        path.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", type=Path)
    for path in ap.parse_args().paths:
        print(f"{path}: migrated {migrate(path)} rows")
