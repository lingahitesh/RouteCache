# Evaluation on the frozen pilot

For methods and evaluation status, see
[RESEARCH_REPORT.md](RESEARCH_REPORT.md) and
[Evaluation status](../release/EVALUATION.md#acceptance-criteria). This document describes the pilot
workflow. For all seven baselines, use the
[nine-pass comparison runner](../eval/README.md#matched-comparisons).

The evaluation tools deliberately do not train, relabel, search thresholds, change
the application database, or make external model calls during preparation/offline scoring.

## Inputs and runner

- Dataset: `eval/final_acceptance_pilot.json`: 24 synthetic groups, each with a seed,
  one paraphrase, one different question, and prewritten reference answers.
- Runner: `scripts/final_evaluation.py`.
- Original failure: `eval/results/final_pilot_01/`.
- Current local regression: `eval/results/final_pilot_03/`. Its inputs match pilot 02.
  After the file renames, pilot 02 requires its earlier source tree.
  The [offline study](../research/README.md) records results and limitations.
- Model/code/config fingerprints, dependency versions, dataset copies, and overlap
  audit: `manifest.json` in the run directory.
- Prior files checked: training groups, pair files, prior traffic batches and router
  labels. Zero casefolded/whitespace-normalized exact matches were found for this
  pilot. This does not prove independence of topics or semantic templates.

This is a diagnostic pilot, not sufficient evidence for a 2% production guarantee.
There are only 24 group templates, and pairs within each group correlate.
The existing fresh-data result must also retain its prior-data overlap and guard-change
caveats. Never merge old and new results merely to obtain a passing bound.

## Commands

Run commands from the project root with the project virtual environment.
Pilot 03 is already prepared and scored locally. Use the next block only for a
new run and choose a directory that does not exist.

```powershell
$run = 'eval/results/final_pilot_04'
.\.venv\Scripts\python.exe scripts/final_evaluation.py prepare --run $run
.\.venv\Scripts\python.exe scripts/final_evaluation.py offline --run $run
.\.venv\Scripts\python.exe scripts/final_evaluation.py benchmark --run $run
```

Do not prepare another directory for the SAME dataset and call it newly untouched
after using its results to change the model, guard or policy. Keep the original
failed result and use a separately reviewed final holdout for a release decision.
The versioned run directory prevents overwriting evidence; it does not restore
statistical independence.

## Supplementary offline analyses

The following commands use the new run variable above after local scoring.
Use cached MiniLM, DeBERTa and NLI weights. The model scripts work offline.
The summary command uses [aggregate usage](../research/pilot_03/profiles.json)
so it can run without private provider recordings.

```powershell
$py = '.\.venv\Scripts\python.exe'
$study = "$run/study"
& $py -m eval.stress_sets --output "$run/hinglish.json" --seed 42
& $py research/score_candidates.py --run $run --hinglish "$run/hinglish.json" --output $study
& $py research/replay_pilot.py --run $run --study $study
& $py research/similarity_baseline.py --study $study
& $py research/summarize_pilot.py --study $study --profiles research/pilot_03/profiles.json --output "$run/summary"
& $py research/estimate_frontier.py --study $study --summary "$run/summary"
& $py research/prepare_review.py --run $run --study $study --output "$run/review"
& $py -m eval.plots pairs --input "$run/offline_rows.jsonl" --output "$run/plots"
```

Review the generated sheets separately. The reference checks apply only to
the 24 original pilot groups. The simulation uses question IDs in place of
provider responses. It cannot provide answer grades.

## Interpreting local scoring

The offline runner supplies a large-tier candidate for each labelled pair and uses
the deployed normalization, guard, adaptive thresholds, router and decision policy.
It records all errors and closes the verifier worker after the run.

It does NOT measure retrieval selection, generated-answer correctness, HTTP
latency or external-provider cost. "Wrong" means acceptance of a different-labelled
candidate, not a manually graded generated answer. A 95% pair-level Wilson upper
bound is descriptive; these synthetic grouped observations are not independent
samples of general production traffic.

The first verifier call includes startup. The warm verifier p95 excludes that first
call and reports its sample count. Local decision time includes embeddings and policy
work, but is not an end-to-end API latency.

## Legacy five-pass live comparison

The following commands reproduce the original pilot design. For a bounded run
that counts retries and fallbacks, use the [matched runner](../eval/README.md#bounded-provider-run).

These commands refer to the prepared local pilot 03. A clean checkout or ZIP
omits ignored run directories. In that case, substitute the newly prepared run
path in both terminals and the grading commands. Use a fresh dedicated server.

```powershell
# Terminal 1: creates a separate benchmark.db and separate logs/recorded responses.
.\.venv\Scripts\python.exe scripts/final_evaluation.py serve --run eval/results/final_pilot_03 --port 8001

# Terminal 2: explicit execution; 72 queries * 5 modes = 360 proxy requests.
.\.venv\Scripts\python.exe scripts/final_evaluation.py benchmark --run eval/results/final_pilot_03 --execute --max-requests 360
```

Modes, in order:
1. RouteCache initial pass through an empty dedicated cache.
2. RouteCache warm pass, repeating the same sequence.
3. Always-small selection, bypassing cache reads.
4. Always-large selection, bypassing cache reads.
5. Router selection, bypassing cache reads.

Each mode receives identical prompts, context and temperature. Initial and warm
RouteCache run before the bypass arms write entries. Tuning is disabled, and recorded
response replay is disabled. Provider retry/fallback behavior remains enabled, so
"always-small" means small-first: actual answering-model counts expose fallbacks.
All arms run through the proxy, including its overhead. Sequential arm order does
not control for provider load changes; a publishable latency comparison needs repeat
runs with fresh isolated caches and counterbalanced baseline ordering.

The server refuses an existing benchmark database. The client verifies the server's
run identity and refuses execution unless its request limit covers the plan. An HTTP
error is saved and aborts the run, rather than being silently omitted or retried.
Partial evidence remains in `live_rows.jsonl`. Request limits are not billing limits:
provider retries and fallback can issue additional calls.

The frozen configuration labels token prices as placeholders and is retained
unchanged. Its reported costs must be labelled configured-price estimates.
Verify the applicable provider/account rates at collection time, record their date
and source in the experiment manifest, and reconcile usage with those rates before
publishing monetary savings. Paid incomplete/failed calls may not appear in recorded
successful-response cost. No billing cap is claimed.

## Answer quality

On a completed live run, review `answer_review.json` against its prewritten references.
Edit only `correct`. Use JSON `true` or `false` for graded answers and `null` for
unresolved judgements and failed requests. Numeric grades such as `0` and `1`
are rejected. Keep every row in its original order and report the unresolved count.

```powershell
.\.venv\Scripts\python.exe scripts/final_evaluation.py summarize --run eval/results/final_pilot_03
```

The command writes `graded_summary.json` in the run directory and preserves
`live_summary.json`. For a second review, pass `--output` with a new JSON file
path. Quality remains unmeasured until grading is supplied.

For a shuffled review sheet that omits model/cache metadata, use
`python -m eval.judge prepare` and `python -m eval.judge apply`.
The latter writes a separate graded copy and answer-level wrong-hit metrics.
`python -m eval.plots live` plots that copy, preserving missing grades as
unmeasured. See [the evaluation tools](../eval/README.md) for exact commands.
For blinded grading after a successful live run, prepare the sheet first.

```powershell
$run = 'eval/results/final_pilot_03'
.\.venv\Scripts\python.exe -m eval.judge prepare --input "$run/live_rows.jsonl" --output "$run/blind_review.json" --seed 42
```

Enter grades in the shuffled sheet before running the next commands.

```powershell
.\.venv\Scripts\python.exe -m eval.judge apply --input "$run/live_rows.jsonl" --review "$run/blind_review.json" --output "$run/graded"
.\.venv\Scripts\python.exe -m eval.plots live --input "$run/graded/answer_review.json" --output "$run/live_plots"
```

## Current release decision

The original failure is preserved in `eval/results/final_pilot_01/REPORT.md`.
The repaired policies now allow verification-free SERVE only for exact,
case- and whitespace-preserving text matches. Nonidentical candidates verify even
at similarity 1.0. Deterministic case checks protect literals and letter-case
questions because the trained verifier itself accepts the Q/q counterexample.

The repair report is `eval/results/case_reuse_fix/REPORT.md`. The saved post-repair
regression run is `eval/results/case_reuse_regression_02/`; it reuses the failed
pilot and is NOT an untouched acceptance set. The original run's fingerprints
intentionally no longer match current code. Do not overwrite those fingerprints
to make an old run appear reproducible under a changed policy.

Router/tuner configuration and model weights were retained.
`check_config_on_pairs.py` now calls the configured decision policy with live
normalization, parity guards, risk-adjusted thresholds and candidate provenance.
It uses the verifier verdict, including for nonidentical candidates above t_high.
Pairs retain direction, case and meaningful whitespace. Conflicting duplicate
labels abort the check, as do evaluation errors; incomplete runs cannot pass.

The checker assumes large-model provenance unless `--source-model small` or a
per-pair `source_model` is supplied. It checks supplied candidates using config
thresholds, not retrieval, runtime tuner state or generated-answer quality.
Use `--output <new-file.json>` to retain the summary and per-pair decisions.
Related pairs are not independent samples; the printed Wilson bound alone does
not establish release safety on a grouped or previously used dataset.

The calibration helper's default fixed-threshold rule also requires verification
for nonidentical candidates. Its explicit similarity-only comparison is not the
deployed policy and no longer supplies config suggestions. Threshold searches
remain development diagnostics; use a separately reviewed fresh holdout for
release acceptance.
