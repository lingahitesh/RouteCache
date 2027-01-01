# Verifier training and policy evaluation

Run commands from the repository root. Keep development pairs, fresh traffic
and frozen evaluation data separate. A batch used to choose a model, adjust
thresholds or change a guard becomes development data.

## Cache admission and reuse

The [admission checks](../app/cache/quality.py) run locally. A cache bypass
does not change the answer returned by the provider on that request.

| Answer type | Cache policy |
|---|---|
| Low risk | Use the ordinary cache lifetime and retrieval policy. |
| Calculation | Check supported arithmetic, fractions, percentages, roots and unit conversions with exact arithmetic. Skip recognized calculations when the result cannot be verified. |
| Medium risk | Cap storage at 24 hours and require similarity of at least 0.90 for reuse. The normal risk threshold and verifier still apply. |
| High risk or time sensitive | Bypass caching for recognized sensitive or changing information. No extra model call is made to check it. |
| Known incorrect | Reject locally detected contradictions and sources marked unsafe or graded wrong for an equivalent question. |

The same checks run before reuse, including exact repeats from older
versions. A rejection changes the request to a miss. A wrong answer for a
different question is evidence about matching and does not condemn the
original answer. A rejected source is scoped to its question, answer and cache
context. A digest retained after eviction prevents reinserting that same
response. A corrected answer can be cached if it passes admission.

Risk classification uses patterns. The reviewed references cover a small
set of known facts. An unflagged answer can still be incorrect. Check both
wrong hits and lost correct hits when evaluating changes. Use a new human
review set for certification and count only served answers in its denominator.

## Saving a new verifier run

Use a fresh checkpoint path for each run of `scripts/finetune_verifier.py`.
For example, `--out models/verifier_run_01` saves the checkpoint there and
creates `models/verifier_run_01_pairs/` beside it. A standard run stores
`ft_train.json` and `ft_test.json` in that directory. Cross-validation stores
`ft_oof_scores.json` there and removes its temporary fold checkpoints.
Both paths must be unused. Existing splits and scores under `data/pairs/`
remain untouched. With `--dry-run`, neither directory is created.

Keep evaluation pairs out of training, calibration and model selection.
Use `scripts/check_config_on_pairs.py` to evaluate a fixed configuration.

The development file contains 25,449 pairs. Grouping by shared queries gives
1,175 connected groups. Check the split before starting a training job.

```powershell
python scripts/finetune_verifier.py data/pairs/from_groups.json --cv 5 --dry-run
```

Removing `--dry-run` and supplying a fresh `--out` trains five fold models
and a final model. Use the out-of-fold scores for calibration. Keep the
evaluation set separate from both steps. New checkpoints record the pair
length in `routecache_preprocessing.json`. Older checkpoints default to 96 tokens.

The original training notes report an out-of-fold AUROC of 0.977. Only
17,557 saved score rows remain, so the full run cannot be reconstructed
from those rows alone. The [research report](RESEARCH_REPORT.md) records the
available artifacts and their provenance.

## Evaluating a fixed configuration

For log-derived data, `scripts/mine_pairs.py export` collects candidates and
`scripts/mine_pairs.py finalize` retains labelled pairs. Review each pair
against the incoming query. Preserve prior labels before running either
command. The [pair format](../release/README.md#pair-format-and-migration)
defines direction and the migration procedure for older logs.

```powershell
python scripts/check_config_on_pairs.py path/to/reviewed_pairs.json --output path/to/new_report.json
```

The checker applies the configured policy to supplied candidates. It measures
reuse decisions. Retrieval coverage and generated-answer correctness require
a [separate evaluation](FINAL_EVALUATION.md). Provider rate limits can extend
collection time. Record waiting time and per-request latency separately.

## Sample size and verdicts

Minimum accepted pairs for a one-sided 95% Wilson upper bound at each ceiling, assuming independent observations.

| Wrong hits | Served pairs needed for 2% | Served pairs needed for 5% |
|---|---|---|
| 0 | 133 | 52 |
| 1 | 222 | 87 |
| 2 | 300 | 118 |
| 3 | 373 | 147 |

The checker reports `TOO_FEW` below its minimum served count (20 by
default). At or above that minimum, `PASS` requires the upper bound to be at
or below the configured ceiling. Otherwise the verdict is `FAIL`.
Correlated pairs and training overlap limit what a passing result establishes.

The 48-pair regression has six accepted pairs and zero incorrect acceptances.
Its upper bound is 31.08% and its verdict is `TOO_FEW`. See the
[current evaluation](../release/EVALUATION.md) for the remaining experiments.

## Router and tuner

The embedding router uses a threshold of 0.25. Historical cross-validation
gave AUROC 0.740 after excluding position-biased labels and 0.729 with the
default rule. The difference was inconclusive. The default rule remains in use.

The shipped configuration uses automatic threshold tuning for semantic
matching. Inspect the running process at `GET /v1/tuning/status`. For an
offline view of the configured baseline and history use
`python scripts/tune_thresholds.py status` and
`python scripts/tune_thresholds.py propose`. The preview shows one optimizer
step before automatic checks. The verifier pass threshold is set separately.

### Automatic changes and rollback

The configured starting thresholds are 0.82 and 1.00. The development
canary uses `data/canary/semantic_dev.json`. Allow extra time at startup
for local scoring. The first start counts new observations from that point,
and a restart under the same guard preserves a partial window. Every 50
eligible observations, the tuner considers the latest 3,000. It can tighten
by at most 0.03 or loosen by at most 0.005 per cycle. A proposal can hold
both values steady. Nonidentical candidates still require verification.

With `review_metric: semantic`, verifier observations and eligible development
pairs inform thresholds. Explicit pair grades override the verifier on the
corresponding served hit. Answer grades are tracked independently. The
status endpoint returns null rates for missing grades. It includes explicit
answer reviews and available judge or user feedback. No extra provider
requests are scheduled by this tuner. See the [final study](../release/research_evidence/semantic_auto_01/REPORT.md).

1. Automatic changes require a working development-only canary. Both the
   active and proposed thresholds must have enough accepted pairs and a
   one-sided 95% Wilson upper bound within the 2% ceiling. A higher observed
   error rate also blocks a move. This applies in both directions. Duplicate
   normalized query pairs count once. The canary checks pair compatibility
   at fixed thresholds, with no retrieval or answer grading.
2. The optimizer keeps its existing evidence and movement limits. A lower
   cache floor must still move down when observations with the exploration
   probability are excluded. The service records the decision before using
   new thresholds. At startup it ignores manual settings and rechecks the
   latest automatic approval against its saved proposal, settings, canary
   identity and review history.
3. A failed active canary at retune or restart resets the thresholds and
   pauses automatic changes. The same happens if more than 2% of at least
   30 distinct pair-reviewed hits since leaving baseline are mismatches. This
   uses the most recent 3,000 reviewed hits at most. User or judge feedback
   submitted through `record_gold` triggers a check immediately. Labels
   imported directly into SQLite are checked at retune and restart.
   An incorrect answer to an equivalent question affects the answer monitor only.

Set `tuning.mode` to `shadow` and restart for observation without changes.
Matched live comparisons and load benchmarks temporarily run in shadow mode
in their isolated processes so thresholds stay fixed across passes.

For an operator reset, stop the worker and run
`python scripts/tune_thresholds.py rollback`. Restart at the configured
baseline. The pause survives restarts. After investigating the reason,
stop the worker again and run `python scripts/tune_thresholds.py resume`
to clear the pause at baseline, then restart. Neither command edits YAML
or enables auto mode. The old unchecked `apply` command is disabled.
The in-process `rollback()` method is available only in automatic mode.

## Historical log batches


Two batches contained 126 and 272 labelled pairs, with 194 equivalent and
204 different pairs in total. The guard blocked 22 equivalent pairs.
The earlier policy reused 149 answers with zero observed wrong hits
(one-sided upper bound 1.78%). One ambiguous Beijing capital question was
excluded before scoring. Treating it as wrong gives 1 in 150 and a 2.93%
upper bound.

Batch 1 exposed a pivot table versus pivot chart mismatch that informed a
guard change. A later audit found training overlap and repeated queries.
These historical results cannot certify the current policy.
