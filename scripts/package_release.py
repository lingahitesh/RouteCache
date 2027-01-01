"""Bundle source plus the verified trained checkpoint; no network calls or Git writes."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "RouteCache/"
MANIFEST = PREFIX + "release/bundle_manifest.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def allowed(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        return False
    if any(part in {".git", ".venv", ".venv-frontend", "__pycache__", "logs",
                    "recorded_outputs", "query_upload_results"} for part in path.parts):
        return False
    if path.name.startswith(".env") and path.name != ".env.example":
        return False
    if any(marker in path.name for marker in (".db", ".sqlite", ".backup")):
        return False
    if path.name == "to_label.json" or path.name.startswith(("from_logs", "groups.before_")):
        return False
    return True


def package(output, working_tree=False):
    commit = git("rev-parse", "HEAD").decode().strip()
    if not working_tree and git("status", "--porcelain", "--untracked-files=normal").strip():
        raise RuntimeError("Commit required source changes before packaging; keep local outputs ignored.")
    tracked = [name for name in git("ls-files", "-z").decode().split("\0") if name]
    forbidden = [name for name in tracked if name and not allowed(name)]
    if forbidden and not working_tree:
        raise RuntimeError("Local-only files remain tracked: " + ", ".join(forbidden))

    artifacts = (json.loads((ROOT / "release/artifacts.json").read_text()) if working_tree
                 else json.loads(git("show", "HEAD:release/artifacts.json")))
    for name, expected in artifacts["files"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise RuntimeError(f"Missing or invalid artifact: {name}")
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise RuntimeError(f"Artifact verification failed: {name}")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    revision = ("working-tree-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                if working_tree else commit[:12])
    final_archive = output / f"RouteCache-0.1.0-{revision}-with-checkpoint.zip"
    archive = final_archive.with_suffix(".zip.partial")
    if archive.exists() or final_archive.exists():
        raise FileExistsError(final_archive)
    if working_tree:
        source_files = sorted(set(name for name in
            git("ls-files", "--cached", "--others", "--exclude-standard", "-z").decode().split("\0")
            if name and allowed(name) and (ROOT / name).is_file()))
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
            for name in source_files:
                bundle.write(ROOT / name, PREFIX + name)
    else:
        subprocess.run(["git", "archive", "--format=zip", f"--prefix={PREFIX}",
                        f"--output={archive}", commit], cwd=ROOT, check=True)
    with zipfile.ZipFile(archive, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        for name in artifacts["files"]:
            if name.startswith("models/"):
                bundle.write(ROOT / name, PREFIX + name)
    # Reopen before reading: freshly written Windows ZipInfo objects can retain
    # backslashes in orig_filename even though their stored headers use slashes.
    with zipfile.ZipFile(archive) as bundle:
        files = {}
        for item in bundle.infolist():
            if item.is_dir():
                continue
            if not allowed(item.filename):
                raise RuntimeError(f"Forbidden archive entry: {item.filename}")
            with bundle.open(item) as stream:
                files[item.filename] = {
                    "bytes": item.file_size,
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                }
    source = {"source_commit": None if working_tree else commit, "base_commit": commit,
              "source_state": "working-tree" if working_tree else "committed"}
    manifest = {**source, "format": 1, "files": files}
    with zipfile.ZipFile(archive, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        bundle.writestr(MANIFEST, json.dumps(manifest, indent=2) + "\n")

    # Verify every file from the completed archive, including the checkpoint.
    with zipfile.ZipFile(archive) as bundle:
        names = [item.filename for item in bundle.infolist() if not item.is_dir()]
        if len(names) != len(set(names)) or set(names) != set(files) | {MANIFEST}:
            raise RuntimeError("Archive contains duplicate or unexpected files")
        for name, expected in files.items():
            with bundle.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                    raise RuntimeError(f"Archive verification failed: {name}")
        for name, expected in artifacts["files"].items():
            if files.get(PREFIX + name) != expected:
                raise RuntimeError(f"Bundled artifact differs from its release manifest: {name}")
    checksum = digest(archive)
    archive.rename(final_archive)
    archive = final_archive
    archive.with_suffix(".zip.sha256").write_text(f"{checksum}  {archive.name}\n", encoding="utf-8")
    result = {"archive": str(archive), **source,
              "sha256": checksum, "bytes": archive.stat().st_size, "files": len(files) + 1}
    archive.with_suffix(".zip.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument("--working-tree", action="store_true",
                        help="snapshot allowed tracked/untracked working files without changing Git")
    args = parser.parse_args()
    package(args.output, args.working_tree)
