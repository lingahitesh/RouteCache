# RouteCache

[![Release](https://img.shields.io/github/v/release/lingahitesh/RouteCache)](https://github.com/lingahitesh/RouteCache/releases/latest)
[![Download checkpoint](https://img.shields.io/badge/Download-Trained%20Checkpoint-blue)](https://github.com/lingahitesh/RouteCache/releases/download/v1.0.0/RouteCache-v1.0.0-with-checkpoint.zip)

**A research prototype for verified semantic caching and routing between language models.**

RouteCache sits between a text-chat application and its model provider. It
retrieves similar cached questions, checks whether their answers are eligible for
reuse, and routes requests needing generation to a small or large model.
The goal is lower cost and latency while controlling incorrect reuse.

The release includes a trained DeBERTa verifier, an embedding-based router,
persistent cache metadata, recovery, observability and evaluation tools.
It is tested for local, single-process use.

**Release decision.** Keep the original MiniLM encoder, the trained DeBERTa
verifier and the existing router. On a shared set of 433 cached answers,
retraining MiniLM improved candidate AUROC from **0.8672 to 0.9085**.
Both models served the same 13 wrong or insufficient answers in their
300-source review samples. The **4.33% failure rate** exceeds the 2% target.
Use this build for local evaluation. Unrestricted reuse remains unqualified.

![Answer failures and question mismatches with 95% intervals](release/research_evidence/validation_01/figures/safety.png)

The samples shared 280 judgments. Three extra challenges exposed a common
failure in both systems. Requests for classroom activities received explanations
of the subjects. Some cached invitations included invented dates or venues.
Treat generated invitations as drafts.

[Human validation and release limits](release/EVALUATION.md#shared-answer-comparison) · [Data and plots](release/research_evidence/validation_01/README.md)

## Model size

The local neural models have **207,136,129 unique parameters**.
The fine-tuned DeBERTa-v3-base verifier accounts for 184,422,913 and
MiniLM-L6-v2 for 22,713,216. The count excludes the position-ID buffer, duplicate
copies of MiniLM and the small calibrated logistic router. The
[original v3 checkpoint](https://huggingface.co/cross-encoder/nli-deberta-v3-base/blob/main/config.json)
uses the DeBERTa V2 implementation in Transformers, which explains the class name in training logs.

Groq serves GPT-OSS-20B and GPT-OSS-120B remotely. [OpenAI lists](https://openai.com/index/introducing-gpt-oss/)
21B and 117B total parameters, with 3.6B and 5.1B active per token respectively.
The ZIP includes the trained verifier and router. MiniLM is loaded separately.

## Live comparison

Human grades now cover three nine-pass runs on two workloads. The table
uses the repaired balanced run and the harder run. Each row shows one
RouteCache pass against the same questions served by each baseline.

| Workload | Correct | Always small | Always large | Hits | Wrong answers on hits | Median | Estimated token savings vs large |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced, cold | 20/20 | 20/20 | 20/20 | 6 | 0 | 581.9 ms | 39.2% |
| Balanced, warm | 20/20 | 20/20 | 20/20 | 20 | 0 | 33.0 ms | 100% |
| Harder, cold | 9/14 | 4/14 | 6/14 | 2 | 0 | 2,161.9 ms | 12.8% |
| Harder, warm | 9/14 | 4/14 | 6/14 | 14 | 5 | 59.5 ms | 100% |

The balanced cold pass reused five exact repeats and one Hinglish paraphrase.
Always small saved 43.1% at the same accuracy. On the harder set, RouteCache
retained 150% of always-large accuracy (9 correct versus 6). Excluding repeats,
RouteCache, router only and exact caching tied at 7/12. Warm replay also
repeated five bad answers despite correct question matching.

These runs predate automatic tuning. They cover five balanced and four harder
groups. Estimates exclude local compute and await billing reconciliation.

[Balanced results](release/research_evidence/human_comparisons/balanced.csv) · [Harder results](release/research_evidence/human_comparisons/harder.csv) · [All nine passes and limitations](release/EVALUATION.md#harder-live-comparison)

![Human grades and cache decisions on the harder comparison](release/research_evidence/human_comparisons/harder.svg)

## Ranking experiments

**Routing.** On the original 1,000 prompts the serving router scored
0.7300 AUROC in repeated cross-validation. On 240 questions from 20 held-out
topics it scored 0.5774, versus 0.6073 for the selected experimental blend.
The paired 95% interval for the gain included zero. Neither met the 0.80 goal
on new topics. The router still uses its original MiniLM features.

**Retrieval.** The separately retrained encoder ranked 558 of 576 intended
entries first, up from 522. In the smaller live study it served 54 of 160
paraphrases, up from 49. On the larger shared-answer workload it served
705 of 1,401 probes versus 707 for the original. Better ranking did not
improve observed answer quality.

![Original and retrained MiniLM across six retrieval comparisons](release/research_evidence/validation_01/figures/ranking.png)

[Router study](experiments/evidence/router_refresh_01/REPORT.md) · [Encoder training](experiments/evidence/semantic_ranking_01/REPORT.md) · [Research methods](docs/RESEARCH_REPORT.md#ranking-experiments)

## Live load test

After the cache and verification fixes, **50 warm requests finished in 0.95 s**,
down from 2.36 s. Live HTTP throughput rose from 21.17 to **52.77 requests/s (2.49×)** and
client p95 latency fell from 2,291 to **889 ms**. Neither warm burst called
the provider. The [offline replay](release/research_evidence/offline_load_01/REPORT.md)
measured only the handler with saved answers. Its median throughput increased
from 33.4 to 186.6 requests/s (**5.58×**) across three warm bursts per version.

![Throughput and client p95 latency for the original run and rerun across five load phases](release/research_evidence/load_02/figures/performance.png)

Both runs returned the expected short answers on all 130 requests. In the
rerun, the verifier recognized five equivalent additions and the number
guard blocked reuse for five changed sums. Provider calls fell from 60 to
55 overall.

In a [separate one-minute load test](release/research_evidence/sustained_load_01/REPORT.md),
80 clients sent new questions to one worker with simulated two-second provider
calls. At least 50 requests were open for 58.95 seconds in total. The longest
continuous stretch was 11.80 seconds and client p95 reached 25.06 seconds.
These counts include queued requests. Sustained live capacity at 50 remains
unproven.

[Load test results](release/EVALUATION.md#live-load-test) · [Latency by request](release/research_evidence/load_02/figures/latency.png) · [Phase measurements](release/research_evidence/load_02/comparison.csv)

## Documentation

- [Interactive evaluation](experiments/report.html) with [a one-command replay](experiments/README.md). Open the downloaded HTML locally to explore routing cost, judge preference and incorrect reuse.
- [Project overview](docs/PROJECT_OVERVIEW.md) covering the request path, pilot and live results.
- [Research report](docs/RESEARCH_REPORT.md): methods, related work, results, figures and limitations.
- [Evaluation criteria](release/EVALUATION.md#acceptance-criteria): acceptance status and remaining experiments.
- [Packaged release setup](release/BUNDLE.md): source plus trained checkpoint.
- [Evaluation workflow](docs/FINAL_EVALUATION.md) for the frozen pilot.
- [Evaluation tools](eval/README.md): workload generation, answer review and plots from recorded results.

## How requests are handled

```mermaid
flowchart LR
    A[Text chat] --> B[Context and generation namespace]
    B --> C[Embedding and cache retrieval]
    C --> D[Guards and risk-adjusted thresholds]
    D -->|Eligible exact repeat| E[Cached answer]
    D -->|Nonidentical candidate| F[Integer addition check or cross-encoder]
    F -->|SAFE| E
    D -->|Miss or conflict| G[Model router]
    F -->|Rejected or unavailable| G
    G --> H[Small or large provider]
    H --> I[Store eligible answer]
```

Reuse depends on context, freshness and provenance as well as similarity.
Nonidentical eligible candidates require verification even at similarity 1.0.
An exact repeat can skip verification only under the configured provenance
policy. The verifier compares questions; it does not independently establish
that the original cached answer was correct.

Cache context preserves prior messages in order and exact temperature. A
generation fingerprint covers both serving models' names, endpoints, output
limits and reasoning effort. Changes invalidate old matches after restart,
without deleting historical rows.

## Setup

Run commands from the project root so relative paths resolve to the same database and model directories. The recorded environment is **Windows with
Python 3.14.5**; validate dependencies separately on other platforms. The lock
file records the tested installation.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt

# For a fresh checkout/extraction only; keep an existing configured .env.
Copy-Item .env.example .env
```

Set `SMALL_LLM` and `LARGE_LLM` in your local `.env` to the configured
provider keys. `JUDGE1` and `JUDGE2` are used by label-generation workflows,
not ordinary chat serving. Use the `api_key_env` names from
`config/config.yaml` if selecting different providers.

The checkpoint-inclusive ZIP contains `models/verifier_ft_deberta/`.
A Git checkout alone does not include the trained verifier: restore the exact
files described in [release/README.md](release/README.md). The pretrained MiniLM
embedding model must be downloaded on first use or already cached. Installation
and first model download require internet access.

```powershell
.\.venv\Scripts\python.exe scripts/verify_release.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [the usage page](http://127.0.0.1:8000/) or
[interactive API documentation](http://127.0.0.1:8000/docs).
`GET /health` reports diagnostics. `GET /ready` returns 200 only when
required components, including the warmed verifier, are ready; otherwise 503.
Health/readiness checks do not generate provider answers.

Use one server worker: SQLite operations are protected within the process,
but the FAISS index is not synchronized across multiple server processes.
The local prototype does not provide authentication or tenant isolation.

## API usage

`POST /v1/chat/completions` supports a **text-only OpenAI-style subset**.

```powershell
$body = @{
    model = "auto"
    messages = @(@{ role = "user"; content = "What is semantic caching?" })
    temperature = 0
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body
```

Uncached chat can make billable provider calls. The response contains `id`,
`object`, `choices` and `x_routecache`. A small-model miss can contain
this metadata excerpt; it is an illustrative shape, not a measured response:

```json
{
  "cache": "miss",
  "zone": "MISS",
  "decision": "small",
  "route": "small-model"
}
```

Other metadata includes similarity, risk flags, candidate conflicts, thresholds,
verifier results, provenance, router score, latency breakdown and estimated USD.
The definitive schema is [app/api/models.py](app/api/models.py).

| Request field | Supported values |
|---|---|
| `model` | `"auto"` |
| `messages` | 1–100 text messages with `system`, `user` or `assistant` role; each content 1–20,000 characters |
| `temperature` | 0–2, default 0 |
| `x_routecache.bypass_cache` | Boolean, default false |
| `x_routecache.force_model` | `"small"`, `"large"` or null |
| `x_routecache.risk_level` | `"default"` only |
| `x_routecache.quality_target` | null only; quality targeting is not implemented |

The request must contain a usable user query. Streaming, tool calls, image
content, arbitrary model names and per-request output limits are unsupported.
Unknown top-level and RouteCache-option fields are rejected. This is not full
compatibility with every OpenAI SDK option.

## Configuration

The defaults below come from `config/config.yaml`.

| Component | Setting |
|---|---|
| Embeddings | `all-MiniLM-L6-v2`, normalized, 384 dimensions |
| Retrieval | FAISS exact inner-product search, top-k 5 |
| Base similarity thresholds | Lower 0.82, upper 1.00 |
| Risk policy | Adaptive, slope 0.05 across seven flags |
| Verifier | Trained local DeBERTa cross-encoder, pass threshold 0.9999 |
| Router | Embedding logistic classifier, large-model threshold 0.25 |
| Hard-query provenance threshold | 0.70 |
| Small / large models | `openai/gpt-oss-20b` / `openai/gpt-oss-120b` |
| Generation | Low reasoning effort; small max output 4,096, large 2,048 tokens |
| Cache lifetime | General 7 days; temporal 1 day |
| Capacity / eviction | 100,000 configured entries, LRU; not a measured scaling result |
| Tuner | [Guarded automatic tuning](docs/TRAINING_AND_TUNING_GUIDE.md#automatic-changes-and-rollback) for question matching. Answer quality is monitored separately. |

The cache starts at 0.82 and 1.00. Risk adjustments apply to the active
thresholds. Similarity zones do not bypass candidate checks.
Use `GET /v1/tuning/status` to inspect active values, the canary and review counts.

The policy named `expected_cost` retains safety gates and threshold-based
routing. Its heuristic cost diagnostics do not establish a calibrated global
cost-minimizing optimizer. Configured prices are placeholder estimates, not
verified current rates or provider billing.

## Implementation and reliability

| Technology | Role |
|---|---|
| FastAPI / Pydantic | API, validation, usage page and schemas |
| Sentence Transformers / PyTorch | Embeddings and trained cross-encoder inference |
| scikit-learn | Calibrated embedding-based router |
| FAISS / SQLite | In-memory vector search and persistent metadata |
| HTTPX | Synchronous provider transport through bounded worker threads |
| PySide6 | Desktop client |
| Pytest | Behavior and regression tests |
| NumPy / Matplotlib | Evaluation calculations and report figures |

Verifier startup/recovery uses a separate worker. Provider retries and fallback
share bounded deadlines; a timed-out provider operation may still finish and
be billed. The serving path uses the cross-encoder; NLI remains experimental.
Both verifier paths validate worker scores and recover from invalid results;
NLI validates both directional probabilities. Development tuning canaries
apply deterministic conflicts and require verification for nonidentical pairs,
including at similarity 1.0. They are fixed-threshold pair checks, not full
retrieval or adaptive-policy evaluations.
[The release guide](release/README.md) explains context-key versioning,
replay compatibility and concurrency boundaries.

### Optional LightGBM router

The optional calibrated LightGBM implementation uses the existing seven query
features. It is implemented but is not enabled or trained in the shipped
configuration. To train a separate artifact from your labelled query JSON:

```powershell
.\.venv\Scripts\python.exe -m pip install ".[lightgbm]"
.\.venv\Scripts\python.exe scripts/train_lightgbm_router.py data/router_labels.json --output data/router_lightgbm.pkl
```

Use your actual label-file path. Records contain `query` and binary `label`
(0 = small model adequate, 1 = large model needed); the existing label loader
keeps the last labelled record per query and ignores unlabelled records.
Calibration requires at least three examples of each class. The command
refuses to replace an existing artifact and never changes configuration.
Its reported training accuracy is an in-sample diagnostic, not held-out evidence.
Evaluate independently before choosing `router.model: lightgbm` and its separate
model path. Load only trusted local pickle artifacts.

## Evidence and reproduction

### Source review and cost

The cache checks the generated answer before storing it. Local rules reject
unsupported calculations, known errors, sensitive or time-dependent answers,
obvious fragments, circular definitions and likely language mismatches.
Low-risk answers, supported calculations and facts covered by a local
reference do not trigger a paid review.

For factual questions and explanations flagged for review, an ordinary
small-model miss can make **one additional large-model call**. It uses the
remaining request deadline, capped at eight seconds, without retries. Only
an exact `PASS` permits storage. The review can make mistakes. The first
caller receives the original answer even if the review fails. Forced routes,
multi-turn conversations, oversized review inputs and answers from the large
model skip caching when independent review is required. Review-required
entries expire within a day and need at least 0.90 similarity for reuse,
in addition to the normal routing and verification checks.

`x_routecache.source_check` records the outcome when review is required.
`source_check_cost_usd` is included in `cost_usd`. Source review is separate
from checking whether two questions are equivalent. The answer audit counts
both wrong and insufficient answers as failures. Automatic threshold changes
use the separate question-matching check.
On the 400 previously reviewed source answers, 326 would have needed an
additional check. This is a workload estimate for that particular sample.
Measure cost, hit rate and latency again on fresh traffic before deployment.

### Offline cache checks

The [development canary](data/canary/semantic_dev.json) contains 407 directed
question pairs, including changes in requested detail, units and language.
Run it from the project root with the local embedding model and trained verifier.

```powershell
.\.venv\Scripts\python.exe -m scripts.check_development_canary
```

This command uses the service's canary loader and safety check at the configured
thresholds. It makes no provider requests and does not set `tuning.canary_path`
or change the tuning mode. Pass `--output` with a new JSON path to save a run.
Keep these development examples separate from training and held-out evaluation.
The labels follow the constructed prompts and have no independent human grade.

The check measures question matching. It cannot establish source-answer
accuracy, retrieval performance or safety on live traffic. Cache admission and
reuse also check reviewed facts, supported calculations and language mismatches.
An answer declined for caching still reaches the original caller.
The earlier 400-hit audit found three mismatched pairs and 18 answer failures.
In the later shared-answer trial, each random sample had zero mismatches,
yet its one-sided 95% upper bound for **answer failures was 6.71%**.
The automatic tuner adjusts matching thresholds in either direction.
Model weights and routing stay fixed.

See the [automatic tuning study](release/research_evidence/semantic_auto_01/REPORT.md)
for the 7,680 hard negatives, retraining results, MiniLM versus MPNet,
automatic controls and proposed factual grounding experiment.

The [earlier offline study](research/README.md) compares both verifiers on 313 pairs,
reports the 51-threshold development sweep and simulates seven baselines.
The [live study](docs/RESEARCH_REPORT.md#live-comparison) reports grades and measured latency separately.

The [training guide](docs/TRAINING_AND_TUNING_GUIDE.md#saving-a-new-verifier-run)
covers checkpoints, data splits and cross-validation scores. The
[evaluation guide](eval/README.md) covers grouped confidence intervals,
stress-pair labels and recording new results.

The synthetic pilot reused **6 of 48 supplied pairs**, with **0 wrong
acceptances**, versus 7 accepted / 1 wrong before repair. It retained all six
correct hits, but reused only **25% of the 24 equivalent pairs**. The descriptive
upper wrong-hit bound is **31.08%**, not 2%. This dataset informed the repair
and is not an untouched acceptance set.

The [historical review](release/research_evidence/validation_01/README.md#historical-review)
confirmed all 24 reference groups and 265 stress-pair labels. The policy
reused only 5 of 120 equivalent Hinglish pairs. This remains a coverage gap.

The [research report](docs/RESEARCH_REPORT.md) separates the three nine-pass runs,
the [live HTTP bursts](docs/RESEARCH_REPORT.md#live-load-test) and the
[offline handler replay](release/research_evidence/offline_load_01/REPORT.md).
The `/metrics` endpoint reports `cost_saved_percent` as `null` until the
estimated baseline cost is positive.

```powershell
# Software checks.
.\.venv\Scripts\python.exe -m pytest tests experiments -q -p no:cacheprovider --capture=sys

# Rebuild the figures offline in fresh directories.
.\.venv\Scripts\python.exe -B release/research_evidence/validation_01/plot.py --output eval/results/validation_figures_rebuild
.\.venv\Scripts\python.exe -B release/research_evidence/live_comparison_02/plot.py --output eval/results/live02_figures_rebuild
.\.venv\Scripts\python.exe -B release/research_evidence/load_02/plot.py --output eval/results/load02_figures_rebuild

# Package current source and checkpoint without committing.
.\.venv\Scripts\python.exe scripts/package_release.py --working-tree
```

Packaging writes a ZIP, checksum and summary under `dist/`. Credentials,
databases, private logs, provider recordings, environments and Git history
are excluded. See the [bundle guide](release/BUNDLE.md) for integrity checks.

## Repository map

```text
app/           API, cache, embeddings, risk, verifier, router, decisions, adapters
config/        Configuration schema and frozen YAML settings
data/          Group/pair datasets and saved router artifact
docs/          Research report, overview, acceptance and evaluation guidance
eval/          Evaluation helpers, synthetic pilot and stress-set tooling
frontend/      Desktop client
models/        Local trained verifier (included in checkpoint ZIP, not Git)
release/       Setup, artifact manifests and research evidence
scripts/       Training, checking, evaluation, figures and packaging commands
tests/         Behavior and regression tests
```
