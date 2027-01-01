# Research evidence ledger

These are curated copies of existing local results, not newly collected experiments.
The report is [RESEARCH_REPORT.md](../../docs/RESEARCH_REPORT.md). The original pilot’s source paths,
byte counts and SHA-256 values are in [sources.json](sources.json). Original frozen
run directories retain their original fingerprints; none were rewritten for this report.

## Final validation

[Human validation, paired retrieval scores and four figures](validation_01/README.md)
cover the historical reviews, the shared-answer trial and routing on new topics.
The extracts and figure builder work offline.

## Live comparison

The [29 December rerun](../EVALUATION.md#live-comparison) is archived separately
from the earlier pilot. Its [source manifest](live_comparison_02/sources.json)
records group IDs, the five recovered hits and SHA-256 hashes for the source
artifacts and the two public extracts. Raw provider replies and private request
logs stay local.

- [Pass metrics](live_comparison_02/comparison.csv) include accuracy, retention, cache hits, attempts, estimated costs and latency for all nine passes.
- [Request observations](live_comparison_02/requests.csv) pair each decision with the earlier route and cache outcome. Each item is a group ID followed by `seed`, `same` (paraphrase), `different` (changed answer) or `repeat`. A value of 1 indicates a correct answer or a compatible hit. Compatibility is blank for generated answers.
- [Performance](live_comparison_02/figures/comparison.svg) and [reuse](live_comparison_02/figures/reuse.svg) are available as SVG and PNG.

From the project root, run the following command with an unused output directory.
The [plot script](live_comparison_02/plot.py) verifies both extracts and checks
the request order and plotted metrics before drawing. It requires no API key
and refuses to replace existing output.

```powershell
.\.venv\Scripts\python.exe -B release/research_evidence/live_comparison_02/plot.py --output eval/results/live02_figures_rebuild
```

## Historical pilot

| File | Interpretation |
|---|---|
| `pilot_before.json` | Original 48-pair synthetic candidate check: 7 served, 1 wrong |
| `pilot_after.json` | Same dataset after repair: 6 served, 0 wrong; development regression |
| `pilot_after_rows.jsonl` | All 48 synthetic pair decisions; no private request logs or provider answers |
| `case_verifier.json` | Raw trained-model versus guarded outcomes on targeted case examples |
| `development_guard_check.json` | Guard-only comparison on 25,449 development pairs; no changed decisions |
| `packaged_validation.json` | Earlier extracted ZIP: 440 tests passed and real-model startup succeeded |
| `sources.json` | Evidence provenance and current data inventory; counts are not training lineage proof |
| `pilot_outcomes.csv`, `guard_reasons.csv` | Tables derived solely from the 48 repaired rows |
| `figures/` | PNG and SVG versions of the two pilot figures |

The original pilot found the issue and informed its repair. The repaired run is
therefore not an untouched holdout. Neither run measures generated-answer quality,
retrieval effectiveness, provider billing, HTTP latency or production traffic.
Timing values belong to those historical runs, before subsequent backend repairs.

The validation file names the exact earlier archive it tested. Documentation-only
repackaging does not make that file a new test execution record. The archive's own
bundle manifest identifies the source included in each subsequent package.

To verify the copied evidence and regenerate figures without inference or network:

```powershell
.\.venv\Scripts\python.exe scripts/build_research_figures.py
```

This uses the existing NumPy/Matplotlib dependencies. It writes only the figures
and derived CSVs in this directory. It does not modify inputs, model weights,
configuration, router or tuner settings. References are in the report and the
adjacent [references.bib](references.bib).
