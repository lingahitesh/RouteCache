# Evaluation tools

Run these commands from the project root. The workload, review and plotting
commands below use local files only; they do not call model providers or change
serving configuration.

| Directory | Purpose |
|---|---|
| `workloads/` | Seeded query sequences from labelled groups, with exact repeats and source hashes |
| `judge/` | Blinded human review sheets, grade validation and answer-level quality metrics |
| `plots/` | PNG/SVG charts from recorded pair checks and matched live runs |
| `baselines/` | Matched comparison of cold and warm RouteCache with seven baselines |
| `metrics/` | Paired cost savings and wrong-hit intervals with optional group resampling |
| `stress_sets/` | Adversarial and code-mixed generators and analysis |
| `results/` | Local generated artifacts and frozen runs; ignored by Git |

## Check paired results

```powershell
.\.venv\Scripts\python.exe scripts/first_evaluation.py eval/results/paired.jsonl --group-field group
```

Supply a JSON array or JSONL with one matched observation per row. Each row
needs numeric, nonnegative `system_cost_usd` and `baseline_cost_usd` and a
JSON boolean `is_wrong`. The wrong-hit fraction uses all supplied rows as
its denominator. Use only hit rows for a per-hit rate and bear in mind that
the savings calculation uses that same subset.

Without an explicit grouping field, the command looks for `family`, `group_id`
and `group` in that order. If none exists it assumes independent rows.
The bootstrap takes 1,000 draws by default, resampling whole groups and
keeping system and baseline costs paired. The estimate weights each row equally.
A zero baseline total makes percentage savings undefined. A zero denominator
in a resample leaves the point estimate available without an interval.

With all successes or all failures, independent binary observations use
two-sided 95% exact binomial limits. A grouped rate with no bootstrap
variation has no reported interval. A single group cannot support an interval.

## Run a local stress test

`scripts/run_adversarial_evaluation.py` sends real requests to the local proxy
and can incur provider charges. It primes the cache with `query_a` and probes
with `query_b` in a separate context for each pair. Supply `--pairs` for
an alternate stress file with both queries, a category and a label.
`equivalent` expects a hit. Both `different` and `non_equivalent` expect a miss.
The runner rejects unknown labels before sending requests. These checks
measure reuse decisions only.

The command defaults to a timestamped file under `eval/results/`. Use
`--output` to choose a new JSON path. Workload, stress-pair and result
writers refuse to replace existing files. The legacy workload generator
adds a short prefix while preserving the full original question, including
case, literal strings and whitespace. Review these synthetic variations before
using them as evidence of paraphrase performance.

## Build Hinglish evaluation pairs

```powershell
.\.venv\Scripts\python.exe -m eval.stress_sets --output eval/results/hinglish_v2_01/pairs.json --seed 42
```

This creates **240 synthetic pairs** in **120 groups**, covering 24 template
families across 13 domains. There are 120 equivalent and 120 non-equivalent
pairs, with 140 easy, 90 medium and 10 hard pairs. Difficulty is an author-assigned
description, not a measured model result. Topics include shopping, recipes,
travel, time, units, support rules, vocabulary, text literals and basic Python.
Near-misses change numbers, units, entities, negation, case, order or code details.
Both labels are balanced across Hinglish-to-English and English-to-Hinglish
directions. Different seeds change order only, not questions or labels.

Records retain the existing pair fields `query_a`, `query_b`, `label` and
`source`, and add stable IDs, `group_id`, `family`, `domain`, `category`,
`difficulty`, `reference_a`, `reference_b`, `language_direction`,
`expected_answer_differs`, `generator_version` and `review_status`.
Labels use `equivalent` and `non_equivalent`, matching the stress-set runner.
The fixed-configuration checker also accepts `different` as a negative label.
Training and model selection reject these evaluation rows even if you copy
the file elsewhere with its metadata intact. The workload generator takes
groups as input instead of pairs.

References are supplied for review; every row is marked `human_review_pending`.
The set is generated from controlled templates and authored examples, not
imported from an external benchmark. Review the Hinglish, labels and answers
before reporting results. Fictional support rules and travel boards include
their facts in each question. Shared templates make rows dependent: keep whole
families together when splitting data, and keep evaluation data out of training
and tuning. The 240 rows are not 240 independent observations and do not establish
code-mixed accuracy or answer quality.

Generation makes no provider calls and changes no serving settings. All writes
use exclusive file creation: an existing output, including the legacy default
`eval/stress_sets/code_mixed_pairs.json`, is never replaced. Choose a new output
path for another run. Existing datasets are not read or modified.

## Build a workload

```powershell
.\.venv\Scripts\python.exe -m eval.workloads --dataset eval/final_acceptance_pilot.json --output eval/results/workload_01 --seed 42 --shuffle --repeats 1
```

The output directory contains `workload.json` and `manifest.json`. With the
24-group pilot and one exact repeat, it contains 96 requests. Each group keeps its
seed before its paraphrase, different question and repeat. Group shuffling is
seeded; query case, whitespace, code and references are preserved. The manifest
records source/output hashes and counts.

The source format is the labelled group schema used by
`final_acceptance_pilot.json`: `id`, `topic`, `seed`, `same`,
`different`, `reference_seed` and `reference_different`. This differs from
the training authoring format in `data/groups.json`. Labels and references need
review; generating a new order does not turn a used dataset into a fresh holdout.

The generated JSON is a list of requests with `query`, `reference`,
`group`, `kind`, `id` and `parent_id`. It can be loaded with the
existing `eval.workload_generator.load_workload` helper. This command prepares
a sequence; it does not execute a benchmark. The frozen pilot runner retains its
existing three-queries-per-group sequence and five-mode plan.

## Matched comparisons

Run from the project root in a fresh process. The default command only prints
the plan. The second command exercises FastAPI, retrieval, routing and the
verifier with local echo responses on the old pilot. Choose a new directory each time.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m eval.baselines.live
& $py -B -m eval.baselines.live --fixture --dataset eval/final_acceptance_pilot.json --groups 5 --repeat-seeds --run eval/results/local_comparison_01
```

Each pass receives identical ordered prompts at temperature zero. Only the
warm pass inherits the preceding cache index and token estimates. All other
passes start with a new index. A dedicated database stores logs and metadata.
Response replay is disabled. The runner requires local model files and stable
thresholds. Shadow observations stay in the run directory.

| Pass | Behavior |
|---|---|
| `routecache_initial`, `routecache_warm` | Configured policy, first cold and then repeated |
| `always_small`, `always_large` | Force the designated tier and skip cache lookup |
| `router_only` | Skip lookup and let the configured router choose |
| `random` | Independent 50/50 tier draws, seeded with 42 by default, no lookup |
| `exact` | Match case-sensitive normalized query and full generation context, respecting expiry |
| `unverified` | Reuse at or above the configured low threshold without a parity or verifier veto |
| `verified_fixed` | Retain parity guards and the serving decision policy, with no risk adjustment to either threshold |

The three cache comparisons use the configured router on misses. The raw
similarity rule is confined to this process. No public endpoint can select it.
Shadow audits can run after a decision. Client timings include in-process
FastAPI work and background tasks, excluding a network hop to a proxy.

### Bounded provider run

The 30 reviewed groups contain 90 distinct questions, or 810 application
requests across all nine passes. For a small run, `--groups 5` samples one
group per category with the given seed, then restores source order.
`--repeat-seeds` adds a fourth request to every group in every pass so
exact reuse is measurable. This changes the workload. Report repeats separately
when interpreting hit rates.

Preview the subset before spending any provider allowance.

```powershell
& $py -B -m eval.baselines.live --groups 5 --repeat-seeds --seed 42
```

Only `--execute` sends prompts to the configured providers. Check credentials,
rates and remaining allowance before running the next command. This example
plans 180 serial requests with a shared ceiling of 200 outbound attempts.

```powershell
& $py -B -m eval.baselines.live --groups 5 --repeat-seeds --seed 42 --execute --max-attempts 200 --run eval/results/live_comparison_01
```

Each retry and tier fallback counts against the same per-run limit. Track
spending across separate runs. A failed request, fallback or exhausted budget
stops collection and leaves partial rows for inspection. Only a complete run
produces a summary. Costs use configured rates and successful responses.
Reconcile them with provider usage before making a billing claim.

`comparison_plan.json` records the actual workload and random choices.
`inputs/` contains the source dataset and legacy pilot fingerprints.
Use `live_rows.jsonl` and `live_summary.json` for provider runs.
`fixture_rows.jsonl` and `fixture_summary.json` only test execution.
Keep recordings and raw logs private.

## Review recorded answers

Use `live_rows.jsonl` from the matched runner or `scripts/final_evaluation.py benchmark`. The
following commands require a live run that has actually collected answers;
they do not create answers or grades.

```powershell
.\.venv\Scripts\python.exe -m eval.judge prepare --input eval/results/run_01/live_rows.jsonl --output eval/results/run_01/blind_review.json --seed 42
```

The review file contains shuffled answers, questions and references, with opaque
review IDs. Model, routing and cache metadata are omitted. Set `correct` to
`true` when the answer is correct and sufficient for the question, `false`
when it is wrong or insufficient, or leave it `null` when unresolved.
Use `notes` to explain a decision. Do not change the question, reference,
answer or review ID, or remove difficult items.

Then apply the grades:

```powershell
.\.venv\Scripts\python.exe -m eval.judge apply --input eval/results/run_01/live_rows.jsonl --review eval/results/run_01/blind_review.json --output eval/results/run_01/graded
```

Add `--require-complete` to reject unresolved grades. The command writes
`answer_review.json`, preserving original fields and changing only `correct`,
and `quality_summary.json`. The original run stays untouched. Reordered review
items are accepted; duplicate, missing, foreign or altered records are rejected.
Numeric 0/1 and string grades are rejected rather than treated as booleans.

The summary distinguishes failed requests, ungraded answers and graded cache
hits. A partially graded hit set has no complete per-hit wrong-answer rate.
With no cache hits, the per-hit rate is undefined (`null`); the per-request
cached-wrong-answer rate is zero. Failures remain in the attempted-request
denominator and cannot receive answer grades. Accuracy describes graded
completed answers, not success across failed requests.

This is a human grading workflow. It does not substitute exact string comparison
or unreviewed model scores for answer correctness.

## Plot saved results

The bundled synthetic candidate regression can be plotted immediately:

```powershell
.\.venv\Scripts\python.exe -m eval.plots pairs --input release/research_evidence/pilot_after_rows.jsonl --output eval/results/pair_plots_01
```

This writes `pair_outcomes.png`, `pair_outcomes.svg` and `summary.json`.
It distinguishes reuse, guard blocks, other rejections and evaluation errors.
Pair labels must be `equivalent` or `different`; these are candidate-level
results, not answer-level grades.

For recorded live results:

```powershell
.\.venv\Scripts\python.exe -m eval.plots live --input eval/results/run_01/graded/answer_review.json --output eval/results/live_plots_01
```

JSON arrays and JSONL are accepted. Live rows use the existing runner's fields:
`id`, `mode`, `query`, `reference`, `answer`, `client_ms`,
`correct` and `metadata` (including `cache` and `cost_usd`).
Failed requests instead carry `error`. Mode/request IDs must be unique.

Comparison charts require identical request IDs, query/reference text, groups
and request order across modes. They show configured-price cost, client p95,
graded-answer accuracy and wrong cached answers per hit. Missing metrics are
marked as unmeasured. A cost–wrong-hit scatter and observed non-dominated set are
produced only with at least two modes, complete answer grades and no failed
requests. Its wrong-hit denominator is all attempted requests. It is a frontier
of the recorded modes, not evidence of global optimality or statistical safety.

All output directories must be new. The tools refuse to overwrite previous
results. The source data is not changed. Use the
[frozen evaluation guide](../docs/FINAL_EVALUATION.md) to collect real measurements,
and the [evaluation status](../release/EVALUATION.md) for unperformed comparisons.
