# Reproducing RouteCache

Use the repository root as the working directory.
For a ZIP that already includes the trained checkpoint, follow [BUNDLE.md](BUNDLE.md).

For a quick demo, open [the interactive report](../experiments/report.html)
in a browser. The [experiment guide](../experiments/README.md) explains the
measurements and the [evaluation checklist](EVALUATION.md) covers release readiness.

1. Create a virtual environment with the Python version recorded in
   `environment.json`. `requirements-lock.txt` records the installed package versions
   of the tested Windows environment. Install with
   `python -m pip install -r requirements-lock.txt`. Other operating systems may
   require different platform wheels; validate them separately. The spaCy English
   model is pinned to its official release wheel URL and SHA-256 checksum.
2. Obtain the trained verifier from the original training output or the project
   owner's release bundle. Copy its files into `models/verifier_ft_deberta/`,
   preserving filenames. `artifacts.json` records the expected SHA-256 values and
   sizes. Do not substitute the unfine-tuned Hugging Face base model.
   A Git clone excludes the checkpoint. The release ZIP includes it.
3. Keep `data/router_model_v2.pkl` at the configured location. Run
   `python scripts/verify_release.py` to check both model artifacts.
4. Set provider credentials using the environment-variable names in
   `config/config.yaml`. The sentence-transformers embedding model also needs to
   be cached or downloaded on first startup.
5. Start `python -m uvicorn app.main:app`. Open `http://127.0.0.1:8000/` for
   request examples. Startup warms the local verifier within its existing timeout;
   failures leave the service degraded. A background monitor retries failed or
   dead verifier workers with backoff from 5 to 60 seconds, using the existing
   inference timeout. Recovery does not require incoming chat requests.
   `GET /ready` returns 200 only after a
   successful inference in a live worker, otherwise 503. `GET /health` returns
   diagnostics. Neither endpoint makes provider generation calls.
6. Run `python -m pytest tests -q -p no:cacheprovider --capture=sys`. For offline validation set
   `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

Provider retries share the adapter's timeout budget. Primary and fallback
models also share an overall budget equal to their configured adapter budgets
(currently 60 seconds combined). Waiting for a worker and retry delays consume
that budget. At most eight transport worker threads run concurrently.
A timed-out synchronous HTTP operation may finish in the background; a client
timeout does not establish cancellation or zero billing at the provider.

## Pair format and migration

Directed evaluation pairs use `query_a` for the incoming question and `query_b`
for the cached question. New log exports include
`"pair_direction": "incoming_cached_v1"`. Case, quoted spaces and code indentation
are preserved. Conservative case-insensitive grouping remains appropriate for
preventing train/test leakage, but not for deduplication or label identity.

For older files produced by this project's log miner:

```powershell
python scripts/migrate_log_pairs.py data/pairs/from_logs.json
```

Migration swaps only unmarked `source: log` records, marks the direction, and
backs up the exact original bytes beside each file. It is idempotent. Already
frozen historical evaluation outputs remain unchanged. Lost case-sensitive
examples cannot be reconstructed from a deduplicated file; re-export original
logs or regenerate pairs from source groups before a future retraining run.
Existing manual labels are preserved and still require human review.

Saved verifier scores apply only to their measured ordered pair; a missing
reverse direction remains unscored. Conflicting duplicate scores are rejected.
Symmetric equivalence training still augments both directions, but rejects
contradictory labels instead of silently choosing one.

## Response replay compatibility

Replay keys now include the provider endpoint and effective request payload,
including token limits and reasoning effort when sent. The key format is
versioned. Older recordings remain on disk but are not reused automatically;
an old recording therefore cannot mask a change in generation settings.

Gemini recordings additionally require the current completion-validation policy.
Responses without a normal `STOP` finish reason, or with empty text, are rejected
before recording or use as a judge verdict. Earlier Gemini recordings remain
on disk but cannot establish that completion check and are not replayed.

## Semantic cache compatibility and concurrency

Context keys use version `v3` and preserve all preceding messages in order,
including the position of system messages among user/assistant turns. Exact
temperature values also form part of the context.

The API includes a fingerprint of both serving models' names, endpoints,
effective output limits and reasoning effort. A change to either serving
model invalidates reuse of existing entries, including fallback answers.
Prices, API credentials and judge configuration are excluded.
Apply configuration edits by restarting the service.

Invalidation prevents matching; it does not delete historical rows. Existing
`v2` entries cannot match `v3` requests, so the semantic cache starts cold after
this upgrade. TTL handling and capacity eviction continue to retire old rows.

Runtime cache and logging operations share a database session lock that spans
SQL execution, result fetching and commit/rollback. Cache insertion and eviction
also hold the cache lock through the corresponding index changes. This fixes
concurrent requests within a process; it does not introduce index synchronization
between multiple server processes.

## Release evidence

For methods, figures and citations, see
[RESEARCH_REPORT.md](../docs/RESEARCH_REPORT.md). The
[acceptance criteria](EVALUATION.md#acceptance-criteria) distinguish implemented software
from missing research experiments. Curated historical results are included under
[research_evidence](research_evidence/README.md) and can be plotted without
provider calls using `scripts/build_research_figures.py`.

The [nine-pass live comparison](EVALUATION.md#live-comparison) has a
[separate offline plot command](research_evidence/README.md#live-comparison).
It uses the published numeric extracts and writes to a fresh folder.

The saved package validation records 440 passing tests and real-model startup
with no provider calls. These establish software behavior, not a 2% wrong-answer
guarantee. Original experimental outputs stay local; selected synthetic results
and artifact manifests are bundled for reproducibility.
