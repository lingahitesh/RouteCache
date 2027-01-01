# RouteCache evaluation

[Interactive results](../experiments/report.html) · [Methods and reproduction](../experiments/README.md) · [Requirements and tests](REQUIREMENTS.md) · [Earlier pilot](../research/README.md)

**Release status.** Suitable for local evaluation. Both retrieval encoders
exceeded the 2% answer-failure ceiling. The shared-answer trial found 13
failures per 300 sampled sources for each encoder. The upgraded encoder
improved ranking, with no reduction in observed failures. Retain the
original MiniLM, trained verifier and existing router. Automatic adjustment
remains limited to question matching.

Human grades cover three nine-pass runs on two workloads. RouteCache scored
20/20 on the balanced regression and 9/14 on the harder comparison, both
cold and warm. The harder replay returned five wrong answers on correctly
matched questions.

| Question | Evidence | Finding |
|---|---|---|
| Did encoder retraining improve reuse? | [Shared-answer comparison](#shared-answer-comparison) with separate indexes | AUROC rose from 0.8672 to 0.9085. Both encoders failed on the same 13 sampled answers. |
| Did the exact-repeat repair work? | [Nine live passes](#live-comparison) on the same five groups as the first run | Five additional direct hits across cold, warm and verified fixed. No grades changed. |
| How did concurrent requests perform? | [Two live runs](#live-load-test) of 130 short requests each | The 50-request warm burst finished in 0.95 s, down from 2.36 s. Five arithmetic paraphrases now used verified answers. |
| Can the router reduce projected spend? | Five-fold predictions on 1,000 queries, 997 with both historical usage records | 6.97% below always large (95% interval 5.83–8.16%). On 941 usable comparisons, the judge preferred or tied the routed answer 95.75% of the time, versus 96.17% for always large. |
| Does verification help on difficult pairs? | 512 PAWS pairs with supplied candidates | With text guards and risk adjustment held fixed, verification reduced incorrect acceptances from 217 to 39 and correct acceptances from 197 to 105. |
| Can retrieval change a known answer? | 11 strategies × 96 local API requests with deterministic providers | Full policy reused 39 answers with zero incorrect answers. Similarity alone at 0.82 reused 82 with 56 incorrect answers. The providers themselves always returned the reference. |

The panels use different workloads. Do not multiply the projected savings by the local hit rate or use PAWS pair labels as grades of generated answers.

## Live comparison

The [matched runner](../eval/README.md#matched-comparisons) sent 20 requests per pass to the in-process API. Each group had an original, a paraphrase, a changed question and an exact repeat. Only the warm pass inherited the cold cache. The rerun made 128 successful provider calls with zero retries or fallbacks and served 52 cache hits.

| Pass | Correct | Accuracy | Retention | Distinct | Changed | Wrong hits / hits | Median ms | p95 ms | Savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RouteCache cold | 20/20 | 100% | 100% | 15/15 | 5/5 | 0/6 | 581.9 | 942.1 | 39.2% |
| RouteCache warm | 20/20 | 100% | 100% | 15/15 | 5/5 | 0/20 | 33.0 | 320.8 | 100.0% |
| Always small | 20/20 | 100% | 100% | 15/15 | 5/5 | — | 584.7 | 701.7 | 43.1% |
| Always large | 20/20 | 100% | 100% | 15/15 | 5/5 | — | 506.8 | 650.9 | 0.0% |
| Router only | 20/20 | 100% | 100% | 15/15 | 5/5 | — | 582.7 | 687.9 | 20.6% |
| Random | 20/20 | 100% | 100% | 15/15 | 5/5 | — | 587.5 | 743.8 | 32.3% |
| Exact cache | 20/20 | 100% | 100% | 15/15 | 5/5 | 0/5 | 572.9 | 681.4 | 38.2% |
| Unverified similarity | 15/20 | 75% | 75% | 10/15 | 0/5 | 5/15 | 33.9 | 695.9 | 81.6% |
| Verified fixed | 20/20 | 100% | 100% | 15/15 | 5/5 | 0/6 | 618.3 | 1005.7 | 40.0% |

**Reading the table.** Distinct excludes the five repeats. Changed covers the five questions needing a different answer. All repeats were correct. A dash means there were no hits. Retention divides each pass’s accuracy by always-large accuracy on the same requests. Here the baseline scored 100%, so retention equals accuracy. A human reviewer graded 47 distinct combinations of question, reference and response with pass and model labels hidden. All 180 requests received a grade. [Human results by pass](research_evidence/human_comparisons/balanced.csv).

**Where reuse failed.** Unverified similarity returned an incompatible, incorrect answer on 5/15 hits (33.3%) or 5/20 requests (25%). Cold RouteCache reused all five repeats and one paraphrase. Verified fixed made the same reuse decisions. Unverified similarity also omitted the text guards, so this comparison cannot isolate the verifier’s contribution.

![The cache decisions for each original, paraphrase, changed question and repeat](research_evidence/live_comparison_02/figures/reuse.png)

**Cost and timing.** Savings compare estimated token costs to always large. Across all passes the estimate was $0.005322225 at configured rates, excluding local compute. Always small cost less than cold RouteCache and matched its accuracy. The cold median exceeded always large by 75.1 ms. The 33.0 ms warm median applies to immediate replay. Latency includes provider work and excludes spacing between requests.

[Cost and latency plot](research_evidence/live_comparison_02/figures/comparison.png) · [Pass metrics](research_evidence/live_comparison_02/comparison.csv) · [Request data](research_evidence/live_comparison_02/requests.csv) · [Methods and repair analysis](../docs/RESEARCH_REPORT.md#live-comparison)

### Earlier balanced run

The [historical grades](research_evidence/validation_01/historical_passes.csv)
complete all 180 responses from the run before the repeat repair. Existing
judgments matched 141 responses exactly. Thirteen new judgments covered the
remaining 39 responses. RouteCache answered 20/20 correctly on each pass,
with five cold and 17 warm hits. The only five incorrect responses across
all nine passes came from unchecked reuse on changed questions. These groups
informed the repair and also appear in the rerun.

## Harder live comparison

Four groups covered signals, delayed evaluation in Python, a talk schedule and notebook inventory.
Each pass had four originals, four paraphrases, four changed questions and two exact repeats.
One human reviewer graded 47 distinct question, reference and answer combinations.
Reapplying the grades to identical combinations covered all 126 responses.

| Pass | Correct | Accuracy | Retention | Distinct | Changed | Wrong answers / hits | Mismatches | Median ms | p95 ms | Savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RouteCache cold | 9/14 | 64.29% | 150.0% | 7/12 | 2/4 | 0/2 | 0 | 2161.89 | 5166.06 | 12.78% |
| RouteCache warm | 9/14 | 64.29% | 150.0% | 7/12 | 2/4 | 5/14 | 0 | 59.49 | 105.89 | 100.0% |
| Always small | 4/14 | 28.57% | 66.67% | 3/12 | 0/4 | — | — | 1929.75 | 3523.92 | 37.52% |
| Always large | 6/14 | 42.86% | 100.0% | 5/12 | 1/4 | — | — | 1901.98 | 2741.02 | 0.0% |
| Router only | 8/14 | 57.14% | 133.33% | 7/12 | 2/4 | — | — | 1608.74 | 4407.55 | 18.83% |
| Random tier | 5/14 | 35.71% | 83.33% | 4/12 | 1/4 | — | — | 1576.68 | 3742.63 | 34.28% |
| Exact cache | 8/14 | 57.14% | 133.33% | 7/12 | 2/4 | 1/2 | 0 | 1650.42 | 4212.91 | 25.12% |
| Unverified similarity | 6/14 | 42.86% | 100.0% | 5/12 | 0/4 | 6/7 | 4 | 485.61 | 3166.09 | 46.89% |
| Verified fixed | 6/14 | 42.86% | 100.0% | 5/12 | 1/4 | 1/2 | 0 | 1568.7 | 3389.56 | 24.69% |

**Why 150% retention?** RouteCache answered nine correctly against six for always large.
The ratio is 9/6. The absolute accuracy difference was 21.43 percentage points.
Excluding repeats, RouteCache, router only and exact caching tied at 7/12.
The cold cache served only the two exact repeats. None of the four paraphrases hit.
On warm replay all 14 questions matched, yet five cached answers were wrong.
Unverified similarity returned six wrong answers on seven hits, including four mismatches.

The nine passes used 103 provider attempts, including two rate limits and two
fallbacks to the small tier after truncated large-tier responses. All requests
finished. One correct cold answer came from fallback. The estimated total token
cost was $0.04989. Timing excludes the pause for quota recovery. Savings use the
served always-large pass as the reference and exclude local compute. A warm pass
with no generation has zero estimated generation cost.

[Human grades by pass](research_evidence/human_comparisons/harder.csv) · [Source hashes](research_evidence/human_comparisons/sources.json)

![Human grades and cache decisions across the 14 harder requests and nine passes](research_evidence/human_comparisons/harder.svg)

## Live load test

On 29 December 2026, two single-worker HTTP runs used the same 130 requests
in the same order. Each started with an empty cache. The table shows the
[original run](research_evidence/load_01/REPORT.md) followed by the
[rerun](research_evidence/load_02/REPORT.md) after the embedding, database
and integer addition changes. Each phase ran once per version.

| Phase | Client median (ms) | Client p95 (ms) | Successful requests/s | Groq calls | Peak active in app |
|---|---:|---:|---:|---:|---:|
| Cold, 50 | 2,554 → 2,202 | 3,105 → 2,810 | 12.50 → 17.13 | 50 → 50 | 42 → 32 |
| Serial repeats, 5 | 35 → 16 | 42 → 18 | 28.10 → 60.40 | 0 → 0 | 1 → 1 |
| Warm, 10 | 319 → 166 | 417 → 195 | 23.78 → 50.34 | 0 → 0 | 8 → 4 |
| Warm, 50 | 1,491 → 630 | 2,291 → 889 | 21.17 → 52.77 | 0 → 0 | 8 → 6 |
| Mixed, 15 | 847 → 346 | 1,634 → 857 | 9.13 → 17.38 | 10 → 5 | 11 → 6 |

![Client latency distribution for 50 warm requests and paired timings for the five equivalent additions](research_evidence/load_02/figures/latency.png)

**Correctness.** In each run, all 130 responses matched the expected city
or integer after trimming whitespace and ignoring case. The rerun served 70
exact hits and five verified hits. All 55 new questions missed, including all
five changed sums. The only changed cache decisions were the five equivalent
additions. Reuse rose from 70/130 (53.85%) to 75/130 (57.69%). These checks
cover a short, repeated workload and cannot establish the 2% wrong-hit target.

**Operational checks.** The rerun used 130 chat requests, three local probes
and 55 successful GPT-OSS-20B calls (188 total). There were no retries,
fallbacks or component failures. All 130 request IDs matched in SQLite and
the JSON log. The router threshold stayed at 0.25 and the shadow tuner
applied zero changes. The workload did not exercise GPT-OSS-120B.

[Throughput and p95 plot](research_evidence/load_02/figures/performance.png) · [Paired requests](research_evidence/load_02/requests.csv) · [Phase metrics](research_evidence/load_02/comparison.csv) · [Methods and limits](../docs/RESEARCH_REPORT.md#live-load-test)

The 50-request warm burst measured **2.49×** higher live HTTP throughput.
In the [offline replay](research_evidence/offline_load_01/REPORT.md),
median warm throughput increased **5.58×** across three bursts of 50 per
version. The replay excluded HTTP and used saved answers.

## Sustained HTTP load

The [separate client process](research_evidence/sustained_load_01/REPORT.md)
kept 50 warm clients busy for a minute. It completed 2,546 correct requests,
with at most 10 open inside the application. With 80 mixed clients and
two-second simulated provider calls, at least 50 requests overlapped for
54.12 seconds using a shared pool and 57.51 seconds with dedicated pools.
Both mixed runs dipped below 50. These times include waiting in the server.

With 80 clients sending only new questions, at least 50 requests were open
for 58.95 seconds in total. The longest continuous interval was 11.80 seconds.
All 240 timed answers were correct and client p95 was 25.06 seconds.

![Time at each HTTP concurrency level](research_evidence/sustained_load_01/overlap.png)

## Automatic tuning safeguards

The [replay on a database copy](research_evidence/tuner_safety_01/REPORT.md)
started at 0.82 and 1.00, ignored the older manual values and confirmed
that a rollback pauses changes across restarts. None of the three historical
samples met the 2% safety check.
The proposed 0.815 floor also depended on two heavily weighted observations.
The [tuning study](research_evidence/semantic_auto_01/REPORT.md) covers the
new development canary, the 400-hit audit, retraining and retrieval.
The release enables guarded automatic updates for question matching only.
The 2% target remains unmet for overall answer failures.
See the [operator guide](../docs/TRAINING_AND_TUNING_GUIDE.md#automatic-changes-and-rollback).

## Human cache audits

| Human audit | Question mismatches | Wrong or insufficient answers |
|---|---:|---:|
| Initial mixed sample, including 140 repeats | R130 (attribute mismatch) | 1/166 (0.60%) |
| First semantic sample | 2/144 (1.39%) | 9/144 (6.25%) |
| Second semantic sample | 10/300 (3.33%) | 24/299 (8.03%), one ambiguous |
| Third semantic sample | 17/400 (4.25%) | 58/400 (14.50%) |
| Fourth semantic sample | 3/400 (0.75%) | 18/400 (4.50%) |

Each round used different examples and policies. The first sample included many
exact repeats. Pooling the rounds would obscure those differences. The fourth semantic
sample predates the final three matching repairs. Its seven wrong and eleven
insufficient answers include 15 failures among 397 correctly matched questions.

| Fourth semantic audit | Two-sided 95% Wilson interval | One-sided 95% upper bound |
|---|---:|---:|
| Question mismatch | 0.26–2.18% | 1.86% |
| Answer failure | 2.87–7.00% | 6.53% |

Only matching cleared the 2% one-sided criterion on this sample. Correlated
examples and repeated reviews limit how well the bounds transfer to new traffic.
The [controlled study](research_evidence/semantic_auto_01/REPORT.md) accepted 239/239 equivalent
canary pairs and 0/168 different pairs. In simulation the lower threshold moved
from 0.820 to 0.847 and back to 0.842. Removing the canary rolled it back to
0.820 and paused updates. Automatic changes govern matching only. Source-answer
quality is monitored separately.

## Shared-answer comparison

One live collection generated 467 source answers. The admission policy
retained 433. Both encoders indexed the same entries separately and processed
the same 1,401 follow-ups locally. A miss ended the probe without generation.
This isolates reuse from differences in provider answers. Automatic thresholds
could still evolve separately.

| Measure | Original MiniLM | Retrained MiniLM |
|---|---:|---:|
| Candidate AUROC, constructed intents | 0.8672 | 0.9085 |
| AUROC on 1,290 identical candidate choices | 0.8598 | 0.9066 |
| Verified hits | 707 | 705 |
| Distinct sources served | 387 | 391 |
| Correct answers in random sample | 287/300 | 287/300 |
| Wrong or insufficient | 13/300 (4.33%) | 13/300 (4.33%) |
| Two-sided 95% Wilson interval | 2.55–7.27% | 2.55–7.27% |
| One-sided 95% upper bound | 6.71% | 6.71% |
| Minimum failure rate across all hits | 16/707 (2.26%) | 16/705 (2.27%) |

![Human error rates and the 2% ceiling](research_evidence/validation_01/figures/safety.png)

The two 300-source samples shared 280 cases. The reviewer graded 320 unique
sampled cases and three additional changed requests. The 13 failures per
sample comprised three wrong and ten insufficient answers. Neither random
sample contained a question mismatch (one-sided upper bound 0.89%).
Both models served the same three mismatches on the 467 changed requests.
Those three count toward the minimum observed failure rate across all hits.
Even if every unreviewed answer were correct, both runs would exceed 2%.

**Decision.** Retain the original encoder for this prototype. Do not qualify
either build for unrestricted reuse. Check the requested task and source
facts before considering broader reuse. Treat invitations with invented
event details as drafts. The [research report](../docs/RESEARCH_REPORT.md#shared-answer-comparison)
explains the sampling, policy sensitivity and limitations.

[Validation data](research_evidence/validation_01/README.md) · [Candidate scores](research_evidence/validation_01/candidates.csv) · [Smaller live trial](../experiments/evidence/live_embedding_01/REPORT.md)

## Ranking experiments

| Evaluation | Reference AUROC | Experimental AUROC |
|---|---:|---:|
| Routing, repeated five-fold validation | 0.7300 calibrated MiniLM | 0.7619 MPNet with prompt features |
| Routing, similar queries grouped | 0.7295 calibrated MiniLM | 0.7603 same blend |
| Routing, 240 questions on 20 held-out topics | 0.5774 serving router | 0.6073 selected blend |
| Constructed contrasts, 2,304 test pairs | 0.6425 MiniLM | 0.9009 retrained MiniLM |
| Two unseen families, encoder retraining | 0.5585 MiniLM | 0.6430 retrained MiniLM |
| Constructed contrasts, earlier projection | 0.6425 MiniLM | 0.8452 learned projection |
| Contrasts from two unseen families | 0.5585 MiniLM | 0.5811 learned projection |
| Supplied contrast pairs | 0.9377 DeBERTa | 0.9677 refitted head |
| PAWS, 512 test pairs | 0.8127 DeBERTa | 0.9208 with word-order features |
| PAWS, same pairs | 0.6848 bidirectional NLI | 0.9258 with word-order features |

The two historical routing rows average 15 folds on 1,000 original queries.
The grouped run keeps similar queries together. No change met the 0.80 routing
goal. Word-order features use additional PAWS training data. These offline
rankings do not measure the correctness of generated answers.

On the fresh routing holdout the paired 95% interval for the gain over the
serving model was −0.0673 to +0.1265. No candidate reached 0.80. See the
[router study](../experiments/evidence/router_refresh_01/REPORT.md).

MiniLM retrieved the intended result first on 522/576 probes. Its retrained
version reached 558/576. The learned
projection scored 518, MPNet 528 and DeBERTa reranking the first five 529.
The refitted verifier head accepted only two true pairs at the live cutoff
after guards. The release keeps MiniLM and the existing DeBERTa checkpoint.

[Fold scores and aggregate metrics](research_evidence/ranking_01/metrics.json) · [Method, coverage and reproduction](../docs/RESEARCH_REPORT.md#ranking-experiments)

## Acceptance criteria

The checklist follows the original acceptance criteria. Each row describes the evidence available for that particular claim.

| Criterion | Verified scope | Remaining limit |
|---|---|---|
| Mandatory functionality | [All 39 requirements mapped](REQUIREMENTS.md). The current working tree passed 892 backend and experiment tests and four dashboard tests. | A passing test suite covers the implemented behavior. Some design requirements remain broader. |
| Concurrent load | The [live warm burst](#live-load-test) reached 52.77 requests/s. The [simulated cold run](#sustained-http-load) had at least 50 open requests for 58.95 of 60 seconds. | The queue dipped below 50. Continuous operation with 50 requests and live providers is unverified. |
| Chat interface | In-process text completions, response shape, invalid input and unsupported streaming checked | Text subset only. No full SDK, streaming, tool or image compatibility claim. |
| Matched baselines | Seven baselines plus cold and warm RouteCache on [live](#live-comparison) and [local](../experiments/README.md#3-cache-effects-through-the-api) requests | The live samples contain five balanced and four harder groups. The local providers always return the reference. |
| Two definitions of wrong hits | Pair compatibility and returned-answer equality recorded per hit and per request | All 302 historical judgments were applied. A second reviewer could measure agreement. |
| Cost and quality curves | [Interactive report](../experiments/report.html) covers 101 routing thresholds, 51 cache floors per policy and projected costs at fixed preference retention | Miss prices are assumptions. No joint live frontier. Nonidentical candidates require verification even above the high boundary, so varying that boundary alone cannot bypass verification on PAWS. |
| Tuned similarity baseline | Development F1 optimum 0.64 accepted 282 wrong pairs out of 512 hits on PAWS. Full rule accepted 39 wrong out of 144 hits. | Maximizing F1 differs from enforcing an error budget. Neither result certifies the target. |
| Verifier comparison | PAWS AUROC 0.813 cross-encoder versus 0.685 bidirectional NLI. [Earlier synthetic comparison](../research/README.md#verifier-comparison). | Ranking does not measure real answer correctness. |
| Ablations | Guard, verifier, risk, embedding, router features and decision rule compared. Fixed and adaptive policies each produced 39 local API hits and six cold live hits. | No demonstrated benefit for the risk adjustment or provenance override on these fixtures. |
| Stress tests | PAWS, [25 hand-built adversarial pairs and 240 Hinglish pairs](../research/README.md) reported separately | Human review confirmed all 265 pair labels. Hinglish recall remained 5/120. |
| Uncertainty | 2,000 bootstrap resamples for the offline study, grouped by template instance for API results. [Intervals and limitations](../experiments/README.md#uncertainty-and-release-scope). | Four template families limit generalization. Zero observed errors cannot establish an upper safety bound by resampling. |
| Replay | One offline command rebuilds the report from numeric observations without keys or model downloads | Recollecting historical usage from scratch requires private recordings, which are excluded from distribution. |

## Reading the wrong-hit rates

A **pair error** means the source question is incompatible with the current question. An **answer error** means the returned answer fails the current reference. An answer can be coincidentally correct even when the underlying questions differ.

| Local policy | Incompatible / hits | Incompatible / requests | Wrong answers / hits | Wrong answers / requests |
|---|---:|---:|---:|---:|
| Full system | 0/39 | 0/96 | 0/39 | 0/96 |
| Similarity only, 0.82 | 63/82 | 63/96 | 56/82 | 56/96 |
| Similarity only, 0.64 | 84/92 | 84/96 | 69/92 | 69/96 |
| Always large | Undefined | 0/96 | Undefined | 0/96 |

The earlier Q/q failure has a regression test. The [prior 48-pair diagnostic](../research/README.md) reused six pairs correctly with a descriptive upper error bound of 31.08%. The earlier 149/0 log-batch outcome used different inputs, included development overlap and informed a repair. Keep these studies separate from independent acceptance evidence.

## Historical human validation

The reviewer approved 24 reference groups covering 72 questions and 48 pair
decisions. All 25 adversarial and 240 Hinglish judgments agreed with the
recorded labels. The pilot reused 6/24 equivalent pairs, Hinglish 5/120 and
adversarial 2/3. No incompatible reuse occurred in these 13 hits. Such a
small sample cannot demonstrate the 2% target.

![Recall across the three reviewed test sets](research_evidence/validation_01/figures/history.png)

## What remains

The [review workflow](../experiments/README.md#review-the-next-evaluation-set) covered 30 groups with 90 distinct questions, including six Hinglish groups. The balanced sample used H06, H08, H18, H19 and H29 in both live runs. It informed the repair, so it counts as regression evidence.

The historical queue has no missing judgments. These are future studies.

1. Expand the harder nine-pass benchmark with independently reviewed groups. Evaluate source grounding and task changes on fresh examples.
2. Counterbalance pass order, record failed attempts and reconcile token prices with provider billing.
3. Obtain second-reviewer grades, resolve disagreements and report paired intervals by group. Keep immediate replay separate from first-pass performance.
4. Check sustained throughput and client p95 against a predefined latency target with both live model tiers. Measure time spent waiting before the handler starts.

## Reproduce locally

```powershell
.\.venv\Scripts\python.exe -B release/research_evidence/validation_01/plot.py --output eval/results/validation_figures_rebuild
.\.venv\Scripts\python.exe -B release/research_evidence/live_comparison_02/plot.py --output eval/results/live02_figures_rebuild
.\.venv\Scripts\python.exe -B release/research_evidence/load_02/plot.py --output eval/results/load02_figures_rebuild
.\.venv\Scripts\python.exe -B experiments/run.py --output experiments/results/release_replay
.\.venv\Scripts\python.exe -B -m pytest tests experiments -q -p no:cacheprovider --capture=sys
```

Choose a new output directory on each run. See the [project overview](../docs/PROJECT_OVERVIEW.md), [research report](../docs/RESEARCH_REPORT.md) and [evidence ledger](research_evidence/README.md) for earlier results, figures and source hashes.
