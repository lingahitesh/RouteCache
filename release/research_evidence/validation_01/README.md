# Human validation and model comparisons

[Research report](../../../docs/RESEARCH_REPORT.md#shared-answer-comparison) · [Release decision](../../EVALUATION.md#shared-answer-comparison) · [Summary data](metrics.json) · [Source fingerprints](sources.json)

## Shared answers

Two separate indexes used the same 433 admitted answers. Each received 1,401
local follow-ups. The [paired scores](candidates.csv) record the intended
group, request type, selected source, cosine similarity and hit flag for each
encoder. Group numbers identify the authored questions. A positive for ranking
requires a matching source group and a near or free paraphrase. A changed
request is always negative. Both encoders chose the same source on 1,290 probes.

The [safety figure](figures/safety.svg) uses the human review of one sampled
hit per source, 300 sources per encoder. Of 320 unique sampled cases, 280
appeared in both samples. Both encoders had 13 failures (three wrong, ten
insufficient), giving 4.33% with a 95% Wilson interval of 2.55–7.27%.
The one-sided 95% upper bound was 6.71%. The three additional failures
on changed requests are outside those samples. Counting only confirmed
failures gives at least 16/707 and 16/705 across all hits. Neither system
met the 2% ceiling. Treat the paired results as dependent.

The [ranking figure](figures/ranking.svg) compares the
[constructed pairs](../../../experiments/evidence/semantic_ranking_01/REPORT.md),
[earlier live trial](../../../experiments/evidence/live_embedding_01/REPORT.md)
and shared-answer probes. The [routing figure](figures/routing.svg) separates
historical development scores from the [held-out topics](../../../experiments/evidence/router_refresh_01/REPORT.md).
The serving encoder and router remain the original models.

## Historical review

All 302 additional judgments are accounted for.

| Review task | Judgments | What they cover |
|---|---:|---|
| First balanced comparison | 13 | 39 responses beyond 141 exact matches to earlier grades |
| Pilot references | 24 | 72 questions and 48 pair decisions |
| Adversarial pairs | 25 | All labels confirmed |
| Hinglish pairs | 240 | All labels confirmed |

The [first run](historical_passes.csv) and [rerun](../live_comparison_02/comparison.csv)
each had 175 correct responses across 180 decisions. All five errors in each
run were unchecked similarity hits on changed requests. The
[historical recall figure](figures/history.svg) covers the three pair sets.
Only 13 hits were accepted across those sets. None was incompatible.

## Rebuild the figures

From the repository root, choose a new output directory for each run.

```powershell
.\.venv\Scripts\python.exe -B release/research_evidence/validation_01/plot.py --output eval/results/validation_figures_rebuild
```

The [plotter](plot.py) checks the probe counts, hit counts, shared source
count and candidate AUROCs against the local extracts. It renders PNG
and SVG files without model or provider access. The human grades are
summarized in the extracts. Source fingerprints identify the archived
inputs, including local review files that are outside the release.
