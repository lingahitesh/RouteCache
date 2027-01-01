# Running the packaged release

The release ZIP includes source, tests, training/evaluation datasets,
the router model and the trained verifier checkpoint. It excludes credentials,
local databases, mined request logs, recorded provider responses, temporary
outputs, virtual environments and Git history.

The [overview](../docs/PROJECT_OVERVIEW.md) describes the request path.
The [research report](../docs/RESEARCH_REPORT.md) includes pilot results,
figures and references.

Extract the ZIP and open a terminal in its `RouteCache` directory.
The recorded dependency environment is Windows with Python 3.14.5; other
platforms require their own dependency validation.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
Copy-Item .env.example .env
```

Set the provider keys in `.env`, verify the model files and start the server.

```powershell
.\.venv\Scripts\python.exe scripts/verify_release.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000/` for usage examples.
Allow a few minutes for local model loading and the 407-pair development
check, especially on CPU. Check `/ready` and `/v1/tuning/status`. The
release starts with automatic semantic threshold tuning. Confirm the canary
reports `ok` and `paused` is false. The [operator guide](../docs/TRAINING_AND_TUNING_GUIDE.md#automatic-changes-and-rollback)
explains the controls. Answer quality is monitored separately.
The trained verifier is already in `models/verifier_ft_deberta/`; no manual
checkpoint restoration is necessary. The pretrained MiniLM embedding model
is not bundled and must be downloaded on first use or already present in the
Hugging Face cache. Dependency installation also requires internet access.

Use one server process. The semantic cache starts empty, and local databases
and logs are created on first run. See [EVALUATION.md](EVALUATION.md) for the available accuracy evidence.

## Integrity and reproduction

The adjacent `.zip.sha256` file records the archive checksum.
Inside the ZIP, `release/bundle_manifest.json` records the source state,
base Git revision and size and SHA-256 of every bundled file except itself.
A working-tree snapshot has `source_commit: null` and is not represented as
committed. A build from a clean commit also records its exact source commit.
The checkpoint and router also have the independent `release/artifacts.json`
manifest checked by `scripts/verify_release.py`.

From the Git checkout, build the same source revision and checkpoint with:

```powershell
python scripts/package_release.py
```

The command requires a clean source checkout, verifies model artifacts before
packaging, refuses tracked local-only files and verifies all archived files.
It creates a ZIP, checksum and JSON summary under ignored `dist/`.

To package current work without committing or changing Git metadata:

```powershell
python scripts/package_release.py --working-tree
```

This snapshots allowed tracked and untracked files and excludes local-only
files even if an earlier commit tracked them. It preserves all local originals.

The ZIP does not include Git history. For evaluation commands that record a Git
revision, use the Git checkout or initialise and commit the extracted source
before preparing a frozen evaluation run.
