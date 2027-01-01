"""Verify local release artifacts without downloading or executing model files."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(root, manifest):
    failures = []
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Artifact path escapes the repository")
        if not path.is_file():
            failures.append(f"MISSING: {name}")
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            failures.append(f"MISMATCH: {name}")
    return failures


if __name__ == "__main__":
    manifest = json.loads((ROOT / "release/artifacts.json").read_text())
    failures = verify(ROOT, manifest)
    print("\n".join(failures) if failures else f"Verified {len(manifest['files'])} release artifacts.")
    raise SystemExit(1 if failures else 0)
