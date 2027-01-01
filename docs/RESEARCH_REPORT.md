# RouteCache: verified semantic reuse and model routing for LLM applications

**Research prototype report · Human review, retrieval and routing experiments**

[Shared-answer trial](#shared-answer-comparison) · [Nine-pass comparison](#live-comparison) · [Live load test](#live-load-test) · [Candidate-pair pilot](#candidate-pair-regression) · [Acceptance criteria](../release/EVALUATION.md#acceptance-criteria) · [Evidence and figures](../release/research_evidence/README.md)

## 1. Abstract

Repeated language-model requests create opportunities to reuse responses, but
similar wording does not guarantee that the same answer remains correct.
RouteCache is a local research prototype combining semantic retrieval,
deterministic mismatch checks, risk-adjusted thresholds, a trained cross-encoder,
and routing between two model tiers. It uses normalized MiniLM embeddings,
FAISS retrieval and SQLite metadata, with context and generation settings
included in cache eligibility. An initial synthetic pilot accepted seven of
48 supplied candidate pairs, including one incorrect reuse involving Q versus q.
After a case-sensitive guard and reuse-policy repair, the same pilot accepted
six pairs with no observed incorrect reuse, retaining all six correct
acceptances. Reusable-pair recall remained 25%, and the descriptive 95% Wilson
upper bound on pair-level wrong reuse was 31.08%, above the 2% design target.
The trained verifier alone assigned the Q/q pair a score above its 0.9999
acceptance threshold, demonstrating a concrete limitation of model confidence.

Human review covered three nine-pass runs on two workloads. RouteCache
answered 20/20 correctly in both balanced runs, cold and warm. Always small
also scored 20/20 at lower cost than cold RouteCache. On harder questions,
RouteCache scored 9/14 against 6/14 for always large. Warm replay reproduced
five wrong answers despite matching all 14 questions.

Retraining MiniLM raised candidate AUROC from 0.8672 to 0.9085 on 1,401
shared probes. Each encoder returned 13 wrong or insufficient answers in a
300-source sample (4.33%, two-sided 95% Wilson interval 2.55–7.27%).
The one-sided upper bound was 6.71%, above the 2% target. The serving
router scored 0.7300 in historical cross-validation and 0.5774 on new topics.
The selected alternative reached 0.6073 on those topics.

In a separate live HTTP test, 50 warm requests completed in 0.95 seconds
after the repairs, down from 2.36 seconds. Throughput rose from 21.17 to
52.77 requests/s and client p95 fell by 61.2%. All 130 short answers matched
their references in both runs. These measurements describe single bursts
on one worker. In a separate minute with simulated provider calls, at least
50 requests were open for 58.95 seconds in aggregate. The longest continuous
stretch was 11.80 seconds.

**Keywords:** semantic caching; model routing; query equivalence; cross-encoder;
cache invalidation; evaluation leakage.

## 2. Introduction and motivation

An exact cache handles repeated text but misses paraphrases. A semantic cache can
broaden reuse, at the cost of accepting queries that resemble one another while
requiring different answers. Changing a number, negation, identifier, quoted
space or letter case can preserve high embedding similarity. For example,
“Is Q uppercase?” and “Is q uppercase?” require opposite answers.

Routing offers another efficiency mechanism: requests that do not need a larger
model can go to a smaller one. The engineering problem is to combine reuse and
routing without allowing a cheaper action to bypass checks protecting answer
appropriateness. A cached answer also has provenance: an answer from one model,
conversation or generation configuration is not automatically suitable elsewhere.

The research questions are:

1. Can deterministic checks and verification reject misleading near-duplicates
   while retaining useful paraphrase reuse?
2. Does risk adjustment improve the cost–wrong-hit trade-off against a tuned
   fixed-threshold policy?
3. Does cache-aware routing reduce measured expenditure while retaining answer
   quality against always-small, always-large and router-only baselines?
4. Which failure cases remain despite high similarity or verifier confidence?

The pilot and live comparison address misleading near-duplicates. The live
comparison also measures token usage and latency, but the fixed and adaptive
policies made the same reuse decisions. A larger study is needed to estimate
the benefit of risk adjustment or model routing.

## 3. Related work and positioning

Sentence-BERT established a practical approach to independent sentence embeddings
for semantic similarity. RouteCache uses a Sentence Transformers model for
candidate retrieval; similarity is a retrieval signal, not an answer-equivalence
guarantee. [Reimers and Gurevych, 2019](https://aclanthology.org/D19-1410/)

GPTCache provides an open-source semantic response cache for LLM applications.
RouteCache examines a particular combination of mismatch guards, mandatory
verification of nonidentical candidates, provenance and generation-aware
invalidation. This report does not claim that semantic caching or verification
is a new invention, or that all existing caches omit verification.
[Bang, 2023](https://aclanthology.org/2023.nlposs-1.24/)

RouteLLM studies learned routing between stronger and weaker models using
preference data. RouteCache's deployed router is a calibrated logistic classifier
over query embeddings. Published RouteLLM savings are not measurements of
RouteCache; different label sources and workloads prevent direct numerical
comparison without a shared experiment.
[Ong et al., 2024](https://arxiv.org/abs/2406.18665)

The cross-encoder uses a fine-tuned checkpoint derived from DeBERTa-v3-base.
DeBERTaV3 describes its underlying pretraining method, rather than a guarantee
of suitability for cache-equivalence classification.
[He, Gao and Chen, 2021](https://arxiv.org/abs/2111.09543)

FAISS supports vector similarity search. RouteCache uses a CPU exact inner-product
index over normalized vectors; it does not demonstrate the large-scale GPU
performance studied in the FAISS paper.
[Johnson, Douze and Jégou, 2017](https://arxiv.org/abs/1702.08734)

The supported contribution is an integrated, inspectable prototype and a
documented failure-and-repair analysis. A new state-of-the-art algorithm or
statistically demonstrated efficiency improvement is not established.

## 4. Problem definition and requirements

For incoming request q, conversation context h, candidate cached question q_c
and cached answer a_c, choose whether to reuse a_c or obtain a fresh answer from
the small or large model. Reuse must respect context compatibility, freshness,
generation settings, candidate checks and provenance.

Let N be evaluated requests, H accepted cache hits, W_p accepted non-equivalent
question pairs, and W_a accepted cached answers judged incorrect or insufficient
for the incoming request. Report:

| Quantity | Definition |
|---|---|
| Cache-hit rate | H / N |
| Pair wrong-hit rate, per hit | W_p / H |
| Pair wrong-hit rate, per request | W_p / N |
| Answer wrong-hit rate, per hit | W_a / H |
| Answer wrong-hit rate, per request | W_a / N |
| Reusable-pair recall | Accepted equivalent pairs / all labelled equivalent pairs |
| Quality retention | 100 × pass accuracy / always-large accuracy on the same requests |
| Cost saving | 1 − total system cost / total baseline cost, with matching accounting scope |

Undefined denominators must be unavailable, never zero. Pair equivalence and
answer correctness differ: distinct questions may share a sufficient answer,
while an answer to an equivalent question may already be wrong. The synthetic pilot
measures W_p alone. The live comparison reports both measures.

The SRS targets include answer-level wrong hits below 2% of served hits,
substantial cost reduction at limited quality loss, and cache responses materially
faster than generation. These are evaluation objectives, not runtime guarantees.
The configured wrong-hit ceiling is monitored by evaluation; individual requests
are not certified to meet a calibrated 2% probability bound.

## 5. System design

```mermaid
flowchart TD
    A[Text chat request] --> B[Validate context and generation namespace]
    B --> C[Embed query and retrieve compatible candidates]
    C --> D[Check freshness and deterministic mismatches]
    D --> E{Candidate eligible?}
    E -->|No| R[Router selects small or large model]
    E -->|Yes| F[Resolve risk-adjusted similarity zone]
    F -->|Below lower threshold| R
    F -->|Eligible exact repeat and provenance| H[Reuse cached answer]
    F -->|Nonidentical eligible candidate| V[Integer addition check or cross-encoder]
    V -->|SAFE| H
    V -->|Rejected or unavailable| R
    R --> P[Provider adapter and bounded fallback]
    P --> S[Store eligible answer and provenance]
    S --> O[Response and decision metadata]
    H --> O
```

### Retrieval, eligibility and invalidation

The embedder produces normalized 384-dimensional vectors using
`all-MiniLM-L6-v2`. FAISS `IndexIDMap2(IndexFlatIP)` supplies exact
inner-product search, equivalent to cosine similarity for normalized vectors.
SQLite stores cache records; the in-memory index is rebuilt at startup.
The model card documents the embedding representation.

Each [embedder](../app/embeddings/embedder.py) retains up to 1,024 recent
vectors keyed by a digest of the exact input. Concurrent requests for the
same text share in-flight encoding within that instance. The vector contains
no cached answer. Retrieval still checks context, expiry and provenance.
The [metadata store](../app/cache/metadata_store.py) fetches neighboring
entries in batches to reduce contention on the shared SQLite connection.
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

Context keys preserve preceding messages in order, including interleaved system
messages, and exact temperature values. A versioned generation namespace covers
both serving models' names, endpoints, effective output limits and reasoning
effort. Changing those settings invalidates matching against old entries after
restart. Prices, keys and judge settings are excluded. Invalidation prevents
reuse; it does not erase historical database records.

### Guards, zones and verification

The candidate guard checks sensitive differences such as numbers, negation,
entities, terms, case-sensitive literals and quoted whitespace. The risk
extractor has seven flags: numbers, negation, entities, code, mathematics,
temporal references and comparisons. The risk score is the fraction of active
flags. With the frozen adaptive policy, thresholds are:

`t_low(q) = min(1, 0.82 + 0.05 × risk(q))`

`t_high(q) = min(1, 1.00 + 0.05 × risk(q)) = 1.00`

The historical runs used these base values. At this starting point, risk changes
only the lower threshold. Guarded updates can subsequently change the base
values used by the service.

Candidates below the lower threshold are rejected. Nonidentical eligible
candidates require an explicit SAFE verdict even at similarity 1.0. Eligible
exact repeats can take the direct path subject to the small-tier provenance and
hard-query rule. The similarity zone alone is not permission to return an answer.
Verification compares questions. It cannot fact-check the stored answer.

After the first load test, the [verifier](../app/verifier/cross_encoder.py)
gained a deterministic check for standalone addition questions. For example,
“What is 101 plus 12?” and “What is the sum of 101 and 12?” express the same
operation with the same literal operands in the same order. The API records
`integer_addition` and a score of 1 for this rule. The score identifies an
exact expression match. Neural inference still handles eligible pairs outside
the rule, and the guard rejects recognized changes in operands or operations.

A normalized vector’s dot product with itself can fall slightly below 1.0.
The [cache lookup](../app/cache/cache_manager.py) allows a tolerance of 10⁻⁶
around 1.0 for case-sensitive identical normalized text. It preserves the raw
score, context, freshness and provenance checks. Different text still requires
verification, even if two embeddings have exactly the same score.

### Routing and decision coupling

The deployed router uses query embeddings with a calibrated logistic classifier.
It routes to the large model at score ≥ 0.25. The hard-query threshold is 0.70
for the cache provenance rule. The configured models are GPT-OSS-20B and
GPT-OSS-120B; the suffixes denote parameter scale, not 20-bit/120-bit precision.

Although named `expected_cost`, the current policy preserves zone and
verification rules and uses the router threshold for model selection. Its
expected-cost table is diagnostic and uses heuristic wrong-answer estimates.
It is not a demonstrated calibrated argmin optimizer over all actions. This
distinction matters when describing the proposed “C3” contribution.

## 6. Implementation and operational capabilities

FastAPI exposes a text-only OpenAI-style chat endpoint and a base-page usage
guide. Requests support system/user/assistant text, model `auto`, temperature,
cache bypass and forced small/large selection. Streaming, tool calls, images,
arbitrary model IDs and per-request output-token limits are not supported.
This is a supported subset, not a full drop-in replacement for every OpenAI
client feature.

The trained binary cross-encoder lives in `models/verifier_ft_deberta`, with
threshold 0.9999 and a 30-second worker timeout. It runs in an isolated worker
with startup warmup and recovery. This legacy checkpoint uses the current
96-token pair preprocessing default; complete historical training provenance
is not reconstructed by the release manifest. A separate NLI implementation is
experimental and is not accepted here as a validated deployment alternative.

Provider adapters use synchronous HTTPX through a bounded pool of eight transport
workers. Retries share a deadline and primary/fallback calls share an overall
budget. A request timeout cannot prove that the provider stopped processing or
will not bill a late completion. Cache and database locks protect operations
within one process. Multiple processes do not share a synchronized FAISS index,
so the documented deployment uses one worker.

The system reports decisions, similarity, thresholds, conflicts, verifier
results, source tier, latency and estimated costs. Readiness requires the
verifier to be usable. A PySide6 client and analytics interfaces are present,
but startup validation is not a complete visual or usability evaluation.

The original runs used shadow mode. The release now allows guarded updates
for question matching. In the later 400-hit human audit, three question
mismatches had a one-sided 95% upper bound of 1.86%. The corresponding
bound for 18 answer failures was 6.53%. The 2% answer target remains open.
The [final controlled study](../release/research_evidence/semantic_auto_01/REPORT.md)
reports held-out verifier results, retrieval experiments, rollback and a
future factual grounding protocol.

The [automatic tuning replay](../release/research_evidence/tuner_safety_01/REPORT.md)
on an isolated database copy ignored a stale manual setting and preserved
the pause after rollback and restart. None of the three development samples
cleared the 2% canary check. Even the historical sample with zero errors in
88 fixed-threshold acceptances had a one-sided 95% upper bound of 2.98%.
The serving configuration, router weights and model artifacts stayed unchanged.

## 7. Experimental setup and evidence provenance

### Data and checkpoints

The local neural models have **207,136,129 unique parameters**.
The fine-tuned DeBERTa-v3-base verifier accounts for 184,422,913 and
MiniLM-L6-v2 for 22,713,216. The count excludes the position-ID buffer, duplicate
copies of MiniLM and the small calibrated logistic router. The
[original v3 checkpoint](https://huggingface.co/cross-encoder/nli-deberta-v3-base/blob/main/config.json)
uses the DeBERTa V2 implementation in Transformers, which explains the class name in training logs.

Groq serves GPT-OSS-20B and GPT-OSS-120B remotely. [OpenAI lists](https://openai.com/index/introducing-gpt-oss/)
21B and 117B total parameters, with 3.6B and 5.1B active per token respectively.
The ZIP includes the trained verifier and router. MiniLM is loaded separately.

| Retained artifact | Current inventory | Interpretation |
|---|---:|---|
| `data/groups.json` | 1,193 groups | Current authoring dataset, not an independent test set |
| `data/pairs/from_groups.json` | 25,449 pairs: 11,674 equivalent; 13,775 different | Development pairs used by the guard regression |
| `data/pairs/ft_oof_scores.json` | 17,557 records | Saved scores, not a complete training provenance record |
| Legacy `ft_train.json` / `ft_test.json` | 1,607 / 543 | Older split files, not asserted to be this checkpoint's training/test split |
| `data/router_labels_v2.json` | 1,000 records | Router label corpus; independent final performance not established here |
| `eval/final_acceptance_pilot.json` | 24 groups / 48 directed pairs | One equivalent and one different pair per synthetic group |

The pair file and authoring groups are separately fingerprinted. Their counts
alone do not establish that the pair file was regenerated from the current
group revision. Grouped five-fold training followed by a final fit was the
documented training procedure; this report did not rerun it or recover every
original parameter. Artifact checksums identify the shipped weights independently.
The [training notes](TRAINING_AND_TUNING_GUIDE.md) report a historical
out-of-fold verifier AUROC of 0.977. The 17,557 retained scores cover only
part of the 25,449 pairs, so this value cannot be reproduced from that file.

The pilot covers Indian number notation, units, arithmetic, scheduling,
spreadsheets, Python, JavaScript, SQL, HTML, CSV and case-sensitive questions.
It is mostly English and cannot establish Hindi-English/code-mixed robustness.
It supplies a large-tier cached candidate to the local policy, bypassing retrieval
selection, and does not generate or grade model answers. References were written
before scoring. Human review has since confirmed all 24 reference groups
and the labels for 265 additional stress pairs.

### Execution and pricing

The recorded release environment is Windows, Python 3.14.5, with dependencies
in `requirements-lock.txt` and `release/environment.json`. Pilot timings
belong to their original local runs; there was no controlled cross-hardware
benchmark or new timing experiment during report preparation.

Configured prices per million input/output tokens are $0.075/$0.30 for the
small tier and $0.15/$0.60 for the large tier. The configuration labels prices
as placeholders. These are retained assumptions, not verified current provider
rates or billed expenditure. Output limits differ: 4,096 tokens for small and
2,048 for large, both with low reasoning effort. Baseline comparisons must
disclose these settings and their possible quality effects.

### Live protocol and grading

The [matched comparison](../eval/README.md#matched-comparisons) used five of the
30 reviewed groups in [the question set](../eval/holdout_v1.json). With seed 42
the sample covered arithmetic (H06), rankings (H08), Python control flow (H18),
an age boundary (H19) and Hinglish (H29). Each group contributed an original
question, a paraphrase, a question requiring a different answer and an exact
repeat of the original, in that order. Each pass therefore had 15 distinct
questions and five planned repeats.

The rerun kept the original order, router weights, shadow tuner, system prompt
and temperature of zero. It used Groq GPT-OSS-20B and GPT-OSS-120B through
the in-process FastAPI client with provider recording replay disabled. Cold
started with an empty cache. Warm immediately repeated the sequence against
that cache. Each other pass started separately. Client latency includes local
processing and provider work. It excludes the 6.5 seconds of deliberate spacing
between provider attempts.

The balanced rerun and harder review used shuffled combinations of question, reference and
response without pass or model labels. Each workload had 47 distinct
combinations. Applying those judgments to repeated combinations covered
all 180 balanced and 126 harder responses. The earlier automated grades
agreed on 47/47 in each workload. There was one human review per workload.
The original balanced run informed the exact-repeat repair. The harder
comparison used four separately screened groups. Both runs predate
automatic threshold updates.

### Concurrent request protocol

The [load benchmark](../eval/load_benchmark.py) ran twice on 29 December 2026,
before and after the cache and verification repairs. Each run used one Uvicorn
worker on Windows loopback, fresh SQLite storage and live Groq generation
with provider replay disabled. The client and server shared an event loop.
Model initialization finished before timing. The router threshold was 0.25,
the verifier threshold was 0.9999 and shadow tuning applied no changes.

Each run began with 45 additions and five identical capital-city questions
whose system messages specified different countries. Five serial repeats
and bursts of 10 and 50 repeats followed. The last burst interleaved five
exact repeats, five equivalent additions and five questions with changed
operands. Checks compared responses with known city names or integers after
trimming whitespace and ignoring case. These 130 requests per run are
separate from the nine-pass answer-grading experiment.

The benchmark released each burst's client tasks together. Throughput divides
successful responses by phase duration. Client latency includes waiting and
delivery. Percentiles use nearest rank. Server overlap counts requests from
application entry through the final response body. Background audits completed
before the next phase. Each phase ran once per version.

### Evidence provenance

[The evidence ledger](../release/research_evidence/README.md) contains copies of
selected aggregate outputs and synthetic pair rows with source paths and hashes.
Private request logs and provider response recordings are excluded. The original
pilot informed the repair; reusing it yields development regression evidence,
not a new holdout. Original code fingerprints remain unchanged in the local
frozen runs. Older 149-hit log-batch results have overlap and post-inspection
repair caveats and are excluded from acceptance claims.

## 8. Results

### Live comparison

[Balanced human results](../release/research_evidence/human_comparisons/balanced.csv)

**Eight passes answered all 20 requests correctly.** Unverified similarity
failed on five. The rerun served 52 cache hits and made 128 provider calls,
all successful on the first attempt, with no fallbacks. Estimated token cost
across all nine passes was $0.005322225. The pooled 175 correct answers out of
180 include repeated observations across strategies and within groups.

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

Distinct excludes the five exact repeats, which every pass answered correctly.
Changed covers the five questions requiring a new answer. A dash means no hits.
Always large scored 20/20, so accuracy and quality retention coincide here.
Savings use the always-large estimate of $0.001053750 as the denominator.
They exclude local compute and have yet to be reconciled with an invoice.

![Accuracy, estimated token savings and median and p95 latency across nine live passes](../release/research_evidence/live_comparison_02/figures/comparison.png)

**Cold performance.** RouteCache saved one call beyond exact caching by
recognizing the Hinglish paraphrase. Its median latency was 581.9 ms against
506.8 ms for always large. Always small matched both strategies on accuracy
and had the lowest estimated token cost among the passes that started empty
and answered every question correctly. The fixed policy matched the adaptive
policy on all six hits. The experiment does not establish an advantage for
adaptive thresholds or for calling the large model.

**Immediate replay.** Warm RouteCache served 19 direct hits and one verified
hit without contacting a provider. The 33.0 ms median reflects a cache
populated with this exact workload. It gives no estimate of the fraction of
future traffic that will be reusable.

![Cache reuse by question type for the five cache-enabled passes](../release/research_evidence/live_comparison_02/figures/reuse.png)

**Where similarity failed.** The unverified pass reused the original answer
for all five changed questions. These errors account for 5/15 hits (33.3%)
and 5/20 requests (25%). For example, a 16-year-old qualifies under “16 or
older” but fails the condition “older than 16”. The same pattern occurred
when a sum became a difference, first place became last, `continue` became
`break` and the requested book changed owners. This baseline applies a fixed
0.82 floor and skips both conflict checks and verification. The difference
therefore measures the combined policy.

#### Effect of the exact-repeat repair

The [first run](../release/research_evidence/validation_01/historical_passes.csv)
contained 45 distinct combinations of question, reference and answer. Exact
matches to existing judgments covered 141 responses. Thirteen additional
judgments covered the remaining 39. Both balanced runs scored 175/180 across
all strategies. In each run all five errors were changed questions served
by unchecked similarity. These totals describe repeated decisions on the
same prompts and cannot be treated as independent accuracy trials.

| Pass | Hits before | Hits after | Additional direct hits |
|---|---:|---:|---|
| RouteCache cold | 5 | 6 | H18 repeat |
| RouteCache warm | 17 | 20 | H08 paraphrase, H18 original and repeat |
| Verified fixed | 5 | 6 | H18 repeat |

The warm H08 paraphrase had already been stored verbatim during the cold pass.
The five recovered hits had raw scores of 0.99999988 or 0.99999994. Successful
provider calls fell from 133 to 128. All other routes and cache outcomes matched,
and accuracy stayed the same in every pass.

Estimated cold cost fell from $0.000663150 to $0.000640875. Relative savings
fell from 44.0% to 39.2% because the always-large estimate also fell, from
$0.001184550 to $0.001053750. Generation lengths vary. Rate limits affected
the first run, so timing differences between runs cannot isolate the repair.

[Pass metrics](../release/research_evidence/live_comparison_02/comparison.csv) · [Paired request data](../release/research_evidence/live_comparison_02/requests.csv) · [Source hashes](../release/research_evidence/live_comparison_02/sources.json) · [Comparison SVG](../release/research_evidence/live_comparison_02/figures/comparison.svg) · [Reuse SVG](../release/research_evidence/live_comparison_02/figures/reuse.svg)

### Harder live comparison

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

[Human grades by pass](../release/research_evidence/human_comparisons/harder.csv) · [Source hashes](../release/research_evidence/human_comparisons/sources.json)

![Human grades and cache decisions across the 14 harder requests and nine passes](../release/research_evidence/human_comparisons/harder.svg)

### Live load test

**The 50-request warm burst completed in 0.95 seconds, down from 2.36 seconds.**
Live HTTP throughput reached 52.77 requests/s, **2.49×** the original 21.17 requests/s.
Median client latency fell from 1,491 to 630 ms and p95 from 2,291 to 889 ms.
Both warm bursts served all 50 answers without calling a provider. In the
cold burst, throughput rose from 12.50 to 17.13 requests/s. Both cold bursts
required 50 live generations, so provider variability affects that comparison.

![Original and rerun throughput and client p95 for cold, serial, warm and mixed workloads](../release/research_evidence/load_02/figures/performance.png)

**Five changes in cache decisions explain all five avoided calls.** Originally,
the retrieval step found the intended candidate for every addition paraphrase,
but the trained verifier rejected all five. The new rule verified those pairs.
The five changed sums still triggered the number mismatch guard. Mixed-burst
throughput increased from 9.13 to 17.38 requests/s as provider calls halved.

| Across all five phases | Original | Rerun |
|---|---:|---:|
| Answers matching the reference | 130/130 | 130/130 |
| Exact hits | 70 | 70 |
| Verified hits | 0 | 5 |
| Incorrect answers among hits | 0/70 | 0/75 |
| Cache hit rate | 53.85% | 57.69% |
| Provider attempts | 60 | 55 |
| Retries or fallbacks | 0 | 0 |

All 25 country-context checks passed in both runs. Recorded router scores
matched across requests, and GPT-OSS-20B handled every generation. The router
and tuner settings were unchanged. The five addition pairs share one template
that informed the repair, so their recovery tests this specific regression.

![Distribution of warm client latency and individual timings for the five arithmetic paraphrases](../release/research_evidence/load_02/figures/latency.png)

**Where time went.** During the 50-request warm burst the median application
timer fell from 97.7 to 7.1 ms. The median per-request difference between
client and application times fell from 1,446 to 624 ms. This gap includes work
outside the timed handler. The current setup cannot separate client scheduling,
server admission, logging and response delivery.

The [offline handler replay](../release/research_evidence/offline_load_01/REPORT.md)
used saved answers and excluded HTTP. In three warm bursts of 50, median
encoder calls per burst fell from 100 to zero. Median throughput rose from
33.4 to 186.6 requests/s (**5.58×** using unrounded rates). The workload
fits the vector cache. The live measurements capture the combined changes
and cannot identify the contribution of each optimization individually.

[Original run](../release/research_evidence/load_01/REPORT.md) · [Rerun](../release/research_evidence/load_02/REPORT.md) · [Phase measurements](../release/research_evidence/load_02/comparison.csv) · [Paired requests](../release/research_evidence/load_02/requests.csv)

### Sustained HTTP load

In the [controlled load test](../release/research_evidence/sustained_load_01/REPORT.md),
a separate process kept clients sending requests to one HTTP worker. We measured
open requests from application entry until the final response body. The count
includes queued work. A local function simulated provider responses. The usual
eight provider slots remained in effect.

With 50 warm clients, the server completed 2,546 correct requests in 60 seconds
and had at most ten open at once. With 80 mixed clients and two-second provider
responses, at least 50 requests were open for 54.12 seconds using a shared
client pool and 57.51 seconds using dedicated pools. Each condition ran once.

With 80 clients sending only new questions and two-second simulated responses,
all 240 timed answers were correct. The application had 34–80 requests open,
with at least 50 for 58.95 seconds in total. The longest unbroken interval
was 11.80 seconds. Throughput was four requests/s and p95 latency was 25.06 s.
The queue absorbed traffic at a considerable latency cost. No run maintained
50 simultaneous requests throughout the minute.

![Request overlap across the five simulated load conditions](../release/research_evidence/sustained_load_01/overlap.png)

### Candidate-pair regression

| Metric | Original pilot | After case repair |
|---|---:|---:|
| Candidate pairs / groups | 48 / 24 | 48 / 24 |
| Equivalent / different | 24 / 24 | 24 / 24 |
| Accepted candidates | 7 | 6 |
| Correct acceptances | 6 | 6 |
| Wrong acceptances | 1 | 0 |
| Observed pair wrong hits per accepted candidate | 14.29% | 0% |
| Observed pair wrong hits per all candidate pairs | 2.08% | 0% |
| Reusable-pair recall | 25% | 25% |
| Descriptive 95% Wilson upper bound, per accepted candidate | 45.23% | 31.08% |
| Evaluation errors | 0 | 0 |

![Accepted candidate pairs before and after repair](../release/research_evidence/figures/pilot_reuse.png)

The repair removed the observed case-sensitive wrong hit without losing the six
correct acceptances in this dataset. Zero wrong observations among six accepted
pairs is weak evidence about the underlying rate. The saved Wilson calculation
is descriptive: group dependence and development reuse also prevent treating it
as a production confidence guarantee.

### Reuse coverage and guard behavior

![Outcome breakdown of the repaired pilot](../release/research_evidence/figures/pilot_outcomes.png)

Of 24 equivalent pairs, 14 were blocked by a deterministic guard, four were not
served for other policy reasons, and six were reused. Of 24 different pairs, 11
were guard-blocked and 13 were otherwise rejected. The safe-looking aggregate
therefore comes with substantial lost reuse under the pilot labels. For instance,
a valid paraphrase expressing three lakh rupees was blocked by an entity mismatch.
Human review confirmed the pilot references and agreed with all 25 adversarial
and 240 Hinglish labels. The system reused 2/3 eligible adversarial pairs and
5/120 eligible Hinglish pairs. Together with the pilot, these studies yielded
13 hits without an incompatible reuse. The small denominator limits the safety
claim. The main loss in the Hinglish set was missed reuse.

![Recall on three reviewed sets](../release/research_evidence/validation_01/figures/history.png)

On the separate 25,449-pair development guard regression, 2,431 of 11,674 equivalent
pairs and 5,461 of 13,775 different pairs were blocked both before and after the
case repair. There were no changed pair decisions. This supports lack of broad
guard-regression change on that file; it does not measure full-policy accuracy
or demonstrate generalization.

### Human cache audits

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
The [controlled study](../release/research_evidence/semantic_auto_01/REPORT.md) accepted 239/239 equivalent
canary pairs and 0/168 different pairs. In simulation the lower threshold moved
from 0.820 to 0.847 and back to 0.842. Removing the canary rolled it back to
0.820 and paused updates. Automatic changes govern matching only. Source-answer
quality is monitored separately.

### Shared-answer comparison

The [first live comparison](../experiments/evidence/live_embedding_01/REPORT.md)
sent 400 requests per encoder. Retraining increased paraphrase hits from
49/160 to 54/160 and total hits from 112 to 117. The paired 95% interval
for the paraphrase gain extended from zero to 7.5 percentage points.
This left open whether higher ranking scores would yield better answers.

The larger experiment used 467 English and Hinglish groups drawn from 30
templates. Generating 467 answers and reviewing 104 took 571 provider attempts,
estimated at $0.020716 at configured rates. Both indexes received the same
433 admitted answers. Each group supplied a close paraphrase, a freer one
and a changed request. All 1,401 probes ran locally per index, with no
generation on misses. Guarded tuning started at 0.82/1.00 in each isolated
run and finished at 0.8242/0.94 and 0.8302/0.94 respectively. Hit counts
therefore reflect the full policy, including its response to each encoder.

| Outcome | Original MiniLM | Retrained MiniLM |
|---|---:|---:|
| Candidate AUROC, all probes | 0.8672 | 0.9085 |
| AUROC, 1,290 identical source choices | 0.8598 | 0.9066 |
| Hits on close / free paraphrases | 381 / 323 | 387 / 315 |
| Hits on changed requests | 3/467 | 3/467 |
| Total hits / distinct sources served | 707 / 387 | 705 / 391 |
| Correct in the random sample | 287/300 | 287/300 |
| Minimum confirmed answer failures across all hits | 16/707 (2.26%) | 16/705 (2.27%) |

The candidate score was cosine similarity. A positive required a paraphrase
and selection of the intended source. These constructed labels measure
ranking. Human review evaluated the actual question match and answer.

One hit was sampled per selected source for 300 sources per encoder. The
samples shared 280 cases. A single reviewer graded 320 unique sampled cases
plus three targeted changed requests. Across those 323 cases, 320 questions
matched, 307 answers were correct, six were wrong and ten were insufficient.
The same three wrong and ten insufficient answers occurred in both random
samples. The following intervals describe each sample separately. Overlap
and repeated templates limit inference about new traffic.

![Question matching and answer quality with Wilson intervals](../release/research_evidence/validation_01/figures/safety.png)

Neither sample contained a mismatch (0/300, one-sided 95% upper bound 0.89%).
Both exceeded the answer target (13/300, 4.33%, two-sided 95% interval
2.55–7.27%, one-sided upper bound 6.71%). The three extra cases, M156,
M174 and M243, requested classroom activities and received explanations.
They fall outside the random samples. Including them in the confirmed
failure count puts both runs above 2% even if every ungraded hit was correct.

A further sensitivity check flagged invented dates or venues in 14 of 16
invitation sources. Each sample contained 12 flagged cases, two already
graded insufficient. Counting all flagged invitations as failures would
raise each rate to 23/300 (7.67%). The primary rates retain the reviewer's
grades. Event details require confirmation before use.

[Validation data and methods](../release/research_evidence/validation_01/README.md) · [Paired candidate scores](../release/research_evidence/validation_01/candidates.csv)

### Ranking experiments

AUROC measures how often a positive example outranks a negative one, counting
ties at half credit. The positive class means a preference for the large model
in routing and equivalent questions in pair tests. Changing a decision cutoff
alone cannot improve the order. The [fold scores and pair metrics](../release/research_evidence/ranking_01/metrics.json)
and the [verifier study](../release/research_evidence/semantic_auto_01/REPORT.md)
describe separate tasks.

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

#### Routing

The 1,000 original queries included 399 large-tier labels. Of those, 209
favored the large answer in both presentation orders and 190 combined a
large win with a tie. Another 56 queries favored the same position in both
orders. The [historical comparison](TRAINING_AND_TUNING_GUIDE.md#router-and-tuner)
scored 0.729 with the default rule and 0.740 after excluding those 56.
Dropping difficult cases changes the population. We retained all 1,000.

Each comparison used five-fold cross-validation, repeated with seeds 13, 14
and 15. Each score above averages 15 held-out fold AUROCs. Only the query
is available at prediction time. The calibrated MiniLM baseline follows
the serving training procedure. The comparisons reuse this corpus for
model selection, so a fresh independently labeled test is still needed.

| Query representation or classifier | Mean AUROC |
|---|---:|
| Word / character TF-IDF | 0.7069 / 0.7039 |
| Prompt features, randomized trees | 0.7193 |
| Linear MiniLM / BGE-base / E5-base / MPNet | 0.7157 / 0.7340 / 0.7449 / 0.7534 |
| Combined kernel classifier | 0.7370 |
| Four encoders with lexical and prompt features | 0.7562 |
| MPNet plus prompt features, lower weight for uncertain training labels | 0.7595 |
| MPNet plus prompt features, equal training weights | 0.7619 |

The last two blend MPNet logistic regression (65%), logistic regression on
prompt features (15%) and randomized trees on the same features (20%).
All test labels stayed fixed. Grouping queries linked by MiniLM cosine
similarity of at least 0.80 or binary character n-gram cosine of at least
0.75 produced 963 connected groups. Across the same three seeds, MPNet alone
scored 0.7489, the equal-weight training variant 0.7603 and the variant with
reduced weights 0.7610. The 0.80 target remains open. No candidate replaced
the serving router or its 0.25 threshold.

The earlier cost simulation used usage records for 997 queries. It estimated
6.97% savings against always large (95% interval 5.83–8.16%). On 941 comparisons,
the judge preferred or tied the routed answer 95.75% of the time, versus
96.17% for always large. At 0.25, 799/997 went to the large tier. The
[threshold sweep](../experiments/README.md) projected 20.1% savings at
0.37 with 90.1% judge agreement. These figures apply to the historical policy.
The new ranking scores alone cannot predict savings or human accuracy.

#### Routing on held-out topics

The [router refresh](../experiments/evidence/router_refresh_01/REPORT.md)
tested 240 questions across 20 held-out topics. The judge preferred the large
model on 77. The serving router scored 0.5774 AUROC, the retrained MiniLM
router 0.6045 and the selected blend 0.6073. The latter gain of 0.0299 had
a paired 95% interval of −0.0673 to +0.1265 across 2,000 topic resamples.
At the 0.25 cutoff, the MiniLM refit missed only five large-model preferences
but sent 209/240 prompts to the large tier, up from 161.

On historical folds the new blend trained on original data alone scored
0.7647 (0.7627 grouped). Adding new examples with confidence weights gave
0.7506 (0.7497 grouped). The different topics and grading conditions make
these development results an unreliable estimate for new prompts.

![Historical and new-topic router scores](../release/research_evidence/validation_01/figures/routing.png)

#### Retrieval and verification

The constructed study contains 7,680 hard negatives and 7,680 positives across
32 families, split into 10,752 training, 2,304 validation and 2,304 test pairs.
A linear projection learned from training differences between embeddings
emphasized distinctions between non-equivalent questions. Validation selected
ridge 0.01 and power 0.5 from 20 settings, allowing up to two percentage points
of first-result recall loss. Mixing original and transformed similarities
selected the transformed score alone. On held-out topics from familiar families,
AUROC rose from 0.7191 to 0.9764. Transfer to two unseen families was weak.
The deployed DeBERTa scored 0.9817 on the unseen-family pairs when given both
questions directly.

| Retrieval over 576 probes | Correct first | Correct in first five |
|---|---:|---:|
| MiniLM | 522 | 575 |
| Retrained MiniLM | 558 | 576 |
| Projected MiniLM | 518 | 576 |
| MPNet | 528 | 576 |
| MiniLM followed by DeBERTa on five candidates | 529 | 575 |

Reranking gained seven correct first choices at a cost of 2,880 pair scores.
It cannot recover candidates absent from the first five. The projection lost
four first choices despite its higher pair AUROC. Neither change was enabled.

The [MiniLM retraining study](../experiments/evidence/semantic_ranking_01/REPORT.md)
updated the last two encoder blocks and selected epoch 12 on validation data.
At cosine 0.82, correct first choices above the cutoff rose from 391 to 445,
and incorrect ones fell from 19 to zero. Performance on entirely unseen
families remained weaker. The larger shared-answer trial also showed how a
gain in ranking can leave the number of wrong answers unchanged.

![Retrieval scores across six settings](../release/research_evidence/validation_01/figures/ranking.png)

With the encoder frozen, refitting the pooler and verifier head selected epoch 16 and
stopped at 20. Average precision rose from 0.9141 to 0.9663 and binary
cross-entropy fell from 1.2038 to 0.2602. At the existing 0.9999 cutoff with
parity rules, true/false accepts fell from 941/88 to 2/0. A validation-selected
cutoff of 0.912462 yielded 634/5 on test (55% recall, 0.78% mismatch among
accepted pairs, nominal one-sided 95% upper bound 1.60%). Replaying the human
audit after rule repairs retained 289/397 matching cases versus 397/397 for
the existing checkpoint. Both blocked the three known mismatches. This
coverage loss rules out a direct replacement.

#### Word order on PAWS

A classifier trained on 49,401 PAWS training examples uses symmetric word
movement, local context and alignment features. The script checks that the
512 frozen test pairs share no normalized sentence with training. The order
model alone scored 0.9109. Adding one quarter of the clipped neural log-odds
to its decision score produced the two PAWS combinations above. The original
MiniLM and alternative embedding similarities scored 0.6620 and 0.6232.
This experiment adds in-domain supervision. The scores are uncalibrated.
PAWS supplies the pair and cannot measure cache retrieval or answer quality.

#### Reproduction

Run [the ranking study](../experiments/ranking.py) from the repository root
with the four encoders cached locally, the trained verifier, PAWS files and
frozen experiment evidence. Choose a new directory for each run. This study
requires no provider calls.

```powershell
$run = "eval/results/ranking_replay_01"
foreach ($stage in "encode","projection","fusion","router","grouped","confidence","confidence_grouped","paws","rerank") {
    .\.venv\Scripts\python.exe -B -m experiments.ranking $run $stage
    if ($LASTEXITCODE -ne 0) { throw "Ranking stage failed at $stage" }
}
```

### Historical local timings and software validation

The current working tree passed 892 backend and experiment tests and four
dashboard tests. The backend run emitted one Starlette test-client deprecation
warning. The following measurements describe an earlier extracted archive.

| Measurement | Saved result | Scope |
|---|---:|---|
| Repaired pilot local decision p50 / p95 | 51.89 / 240.64 ms | Embedding/policy path, not HTTP or generation |
| Warm verifier p50 / p95 | 128.09 / 182.71 ms | 18 warm calls |
| First verifier call | 23.57 seconds | Includes worker/model startup |
| Extracted package test suite | 440 passed, 1 warning, 66.35 seconds | Software behavior tests |
| Extracted package real-model startup | `/` and `/ready` returned 200 | Zero provider generation calls |

Cold and warm measurements must not become a claim of uniformly subsecond
startup or a measured speedup against generation. The timing run predates
subsequent backend repairs. The saved validation identifies its exact archive;
later documentation packaging is not a fresh performance run.

All three nine-pass runs measured sequential requests. The separate live
load test measured short bursts at the existing thresholds. The live trade-off
between cost and errors across a range of thresholds remains open.

## 9. Ablations and error analysis

The targeted raw-model/guard comparison is the strongest available diagnostic.
For the Q/q uppercase pair, the raw cross-encoder score was approximately
0.99998784, exceeding the 0.9999 threshold and producing SAFE. Reversing the pair
also produced SAFE at approximately 0.99999022. The deterministic guard produced
UNSAFE in both directions. A quoted `islower()` counterexample likewise
passed the raw model and was blocked. These are specific counterexamples, not
evidence that all case errors are solved.

Two causes interacted: embedding similarity did not safely establish text
identity, and the learned verifier itself was confidently wrong on case.
Verification of nonidentical high-similarity candidates is necessary but
insufficient for this example; literal-sensitive checks also matter. Conversely,
equivalent-pair blocks show that conservative checks can reduce useful reuse.

| Design comparison | Available evidence |
|---|---|
| Raw verifier vs deterministic guard | Targeted case examples retained |
| Original vs repaired reuse policy | Same 48-pair development regression |
| Adaptive vs fixed thresholds | Six identical cold live hits and 39 local API hits each |
| Development-tuned similarity vs full policy | On 512 PAWS pairs, similarity at 0.64 accepted 282 incompatible pairs out of 512 hits. Full policy accepted 39 out of 144. |
| Cross-encoder vs NLI | PAWS AUROC of 0.813 vs 0.685 |
| Cache-aware policy vs independent cache/router | The available fixtures did not demonstrate a provenance override benefit. |
| Embeddings and router features | [Offline comparisons and uncertainty](../experiments/README.md) |
| Adversarial and code-mixed traffic | [25 adversarial and 240 Hinglish pairs](../research/README.md). Hinglish recall was 5/120. |

The [offline routing study](../experiments/README.md) estimated 6.97% savings
against always large on 997 queries with usage for both tiers. Its larger
historical workload and preference labels differ from the five live groups
and their correctness grades. Pooling the estimates would obscure that difference.

## 10. Limitations and next research steps

The main limitations are the small synthetic pilot, correlated pairs, development
reuse, incomplete checkpoint training lineage, possible annotation ambiguity,
and only one human review per live workload. Very high neural
scores are not calibrated correctness probabilities. The 96-token verifier
preprocessing can omit important distinctions in long requests. English-oriented
embeddings and guards require separate code-mixed evaluation.

The live load test launched 50 clients together. Peak application overlap
was 42 cold and eight warm before the repairs, then 32 cold and six warm.
Faster completion can reduce overlap. The separate sustained test counts
queueing inside the HTTP application and uses simulated responses. A live
capacity test should specify a latency target, measure waiting time before
handler entry and include longer requests, both model tiers and a working
set larger than the vector cache.

Operationally this is a local single-process prototype. Authentication, tenant
isolation, shared multiworker indexing and complete OpenAI feature compatibility
are outside the demonstrated release. Estimated API costs omit unmeasured local
compute and may miss charges for unsuccessful or late provider work.

Freeze a reviewed, group-disjoint workload and references before scoring.
Preserve configuration, model and dataset hashes. Counterbalance strategy order
while matching request order and generation settings. Include difficult prompts
where the two tiers may disagree. Use development data to select thresholds
and reserve the final holdout for evaluation. Record usage, latency, failures,
cache state and answers, then grade correctness independently of pair labels.

Report paired, group-level bootstrap intervals for cost/quality differences and
router metrics where the sampling design permits them. Resampling individual
pairs ignores shared templates. A zero-error bootstrap can be misleading for
rare wrong hits; report an appropriate upper-bound analysis and its assumptions,
not a degenerate zero-width interval. Retain failed and successful runs.
Replay can reuse recorded outputs without another paid generation run when keys
and generation settings match; initial collection still costs money and incomplete
recordings cannot substitute for missing observations.

## 11. Conclusion

Verification prevented the five changed-question errors seen with unchecked
reuse on the balanced set. The harder replay exposed a separate failure mode.
A correct match can preserve an incorrect answer indefinitely within its cache
lifetime. The next grounding experiment should compare independent factual
checks against bypassing reuse, measuring answer errors, coverage, latency and
cost per correct response on fresh groups.

The selected router scored 0.6073 on new topics with an uncertain advantage
over the serving model. Retraining the encoder improved ranking but left
the sampled failure rate at 4.33% in both systems. Retain the original
MiniLM index, existing router and trained verifier for local evaluation.
Guarded automation adjusts semantic thresholds only. The evidence does
not support unrestricted reuse or sustained live capacity at 50 concurrent
requests.

## 12. References and reproducibility appendix

1. Reimers, N., and Gurevych, I. (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). EMNLP-IJCNLP.
2. Bang, F. (2023). [GPTCache: An Open-Source Semantic Cache for LLM Applications Enabling Faster Answers and Cost Savings](https://aclanthology.org/2023.nlposs-1.24/). NLP-OSS.
3. Ong, I., et al. (2024; revised 2025). [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665).
4. He, P., Gao, J., and Chen, W. (2021). [DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing](https://arxiv.org/abs/2111.09543).
5. Johnson, J., Douze, M., and Jégou, H. (2017). [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734).
6. Sentence Transformers. [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

Machine-readable citations: [references.bib](../release/research_evidence/references.bib).

The [evaluation tools](../eval/README.md) provide seeded workload preparation,
blinded human review, validated answer-level metrics and plots of recorded runs.
The balanced and load plots can be rebuilt offline from the published numeric extracts.
Use a fresh output directory each time.

From the repository or extracted release root:

```powershell
# Rebuild the validation, nine-pass and load-test plots offline.
.\.venv\Scripts\python.exe -B release/research_evidence/validation_01/plot.py --output eval/results/validation_figures_rebuild
.\.venv\Scripts\python.exe -B release/research_evidence/live_comparison_02/plot.py --output eval/results/live02_figures_rebuild
.\.venv\Scripts\python.exe -B release/research_evidence/load_02/plot.py --output eval/results/load02_figures_rebuild

# Check the trained verifier and router artifact identities.
.\.venv\Scripts\python.exe scripts/verify_release.py

# Re-run software checks; this is not a new research evaluation.
.\.venv\Scripts\python.exe -B -m pytest tests experiments -q -p no:cacheprovider --capture=sys
```

For a new frozen experiment, follow [FINAL_EVALUATION.md](FINAL_EVALUATION.md)
from a Git checkout so the runner can record the revision. Do not overwrite old
runs or relabel the repaired pilot as untouched. The release ZIP includes the
verifier checkpoint and curated evidence; the pretrained MiniLM embedding cache,
private logs and provider recordings are not bundled.
