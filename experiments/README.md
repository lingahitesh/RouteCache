# RouteCache experiments

[Open the interactive report](report.html) locally in a browser. It contains its own data and runs without credentials, network access or an application server. GitHub's source viewer displays the HTML as text.

The [semantic ranking study](evidence/semantic_ranking_01/REPORT.md) compares retrieval, verification and transfer to human-reviewed pairs. The [router retraining study](evidence/router_refresh_01/REPORT.md) records the separate decision to keep the original router.

The [live MiniLM comparison](evidence/live_embedding_01/REPORT.md) measures cache hits, candidate ranking and answer quality across 800 matched requests using separate indexes.

## Review the next evaluation set

The [candidate questions](../eval/holdout_v1.json) are separate from the measured studies below. A reviewer should start with the generated page to avoid seeing the proposed answers first. Generate a new local review from the project root with

```powershell
.\.venv\Scripts\python.exe -B experiments/holdout.py --output eval/results/new_review
```

Open `review.html` in that directory. For each group, pick the question requiring a different answer. Then check whether both references are correct, the two paraphrases are interchangeable, and the wording sounds natural. Flag any ambiguous item or familiar training example. Download the decisions before closing the page. The same page can resume a partial review.

The review is bound to the question content. To check a completed export, supply its path to `experiments/holdout.py --check`. The checker rejects missing decisions or altered IDs and reports any flagged groups. It does not verify the reviewer's identity. Keep review exports private. Resolve flags in a newly versioned set and review again before scoring.

The audit checks case-folded, whitespace-normalized matches and compares word sequences after masking numbers and punctuation. It preserves a deliberate within-group case contrast. It cannot exclude every paraphrase or shared concept. The audit lists the sources available on that machine. A clean checkout may lack local training or experiment files.

## A one-minute walkthrough

1. Start with the routing slider at **0.25**. The router chose large on 799 of 997 matched historical questions. Move to 0.37. The estimated saving grows from 7.0% to 20.1%, while judge agreement drops from 95.7% to 90.1%. Ask which trade-off the application can afford.
2. Switch the cache panel from verified to similarity only. At 0.82 the number of incorrect pairs jumps from 39 to 274. Verification helps, yet many unsafe matches survive.
3. Show the local API table. Two questions can require opposite answers even when their embeddings coincide. Exact text keys found all 24 repeats. Checking only the nearest candidate missed all six repeats in the letter-case group.
4. Explain what to try next. Compare exact-first retrieval with the current top candidate on a fresh set of case-sensitive and role-reversal questions. Preserve context, expiry and provenance checks. The demo changes no production settings.

## Reproduce the report

From the project root, with Python 3.11+ and the project's NumPy and SciPy versions installed, run

```powershell
.\.venv\Scripts\python.exe -B experiments/run.py --output experiments/results/my_replay
```

Open `report.html` in that new directory. `summary.json` contains all points, denominators, bootstrap intervals and the IDs of misclassified PAWS pairs. The runner refuses an existing output directory. The three [evidence files](evidence/) hold numeric observations, labels and metadata. They exclude prompts, generated text and credentials. No application import, provider or model weights are required for this replay.

For new measurements, use the project's full environment and a fresh directory per run.

```powershell
.\.venv\Scripts\python.exe -B experiments/run.py --demo --output experiments/results/local_api
.\.venv\Scripts\python.exe -B experiments/run.py --collect --demo --output experiments/results/local_study
```

- `--demo` runs FastAPI in process with the local embedding model, verifier and router. The provider adapters return deterministic references. SQLite and logs stay in the new output directory. Other sections use the bundled observations.
- `--collect` refits temporary fold models and scores PAWS. It needs the local router labels, original private provider recordings, PAWS splits, historical pair files, frozen prices, verifier checkpoint and cached MiniLM, BGE and NLI weights. Private recordings are excluded from the bundle. Without `--demo` this option reports only routing and pair scoring.
- `config.json` controls the experiment. The serving configuration is read during collection. Model downloads are disabled. Keep raw runs under `experiments/results/`, which Git ignores. Existing studies under `eval/results/` and `research/` remain separate.

## 1. Choosing a model

The 1,000 queries have unique case-folded, whitespace-normalized texts. A stratified five-fold split produced out-of-fold predictions for four calibrated models using the same folds and regularization (C = 0.001). The positive label means the larger model was needed in the saved two-order comparison. There are 399 positives. Related questions can still span folds. Previous development used this corpus, so these are internal comparisons.

| Features | AUROC, 95% interval | Binary label accuracy at 0.25 |
|---|---:|---:|
| Length only | 0.582 (0.548–0.617) | 48.7% |
| Seven handcrafted signals | 0.597 (0.564–0.634) | 45.7% |
| Embedding | 0.731 (0.700–0.760) | 57.0% (53.9–60.0%) |
| Combined | 0.731 (0.700–0.760) | 56.4% |

The embedding model orders examples better than the simpler signals. At the saved threshold, always predicting the majority label would score 60.1% accuracy. The router escalates many ties. **Binary label accuracy and judge agreement answer different questions.**

We matched both answers for 997 queries by provider model, exact answer and output token count, requiring a unique saved record per tier with reported usage and no replay flag. This is a content match, without a shared request ID. Three incomplete or ambiguous matches were excluded. The judge (`gemini-3.5-flash-lite`) favored large on 399 comparisons, small on 36 and tied on 506. We excluded 56 position-biased comparisons from agreement. The training labels retain their original handling of these cases. Selecting either model earns agreement for a tie. Both answers can be wrong.

| Selection rule | Large / 997 | Win or tie / 941 | Projected USD | Recorded provider p95 |
|---|---:|---:|---:|---:|
| Always large | 997 | 96.2% | 0.614 | 3,564 ms |
| Always small | 0 | 57.6% | 0.240 | 2,044 ms |
| Random | 510 | 76.1% | 0.433 | 3,271 ms |
| At least 120 characters | 508 | 79.0% | 0.440 | 3,228 ms |
| Embedding at 0.25 | 799 | 95.7% | 0.571 | 3,534 ms |

Historical input/output prices per million tokens are $0.17/$0.36 for small and $0.33/$0.71 for large, from [the frozen profile](../research/pilot_03/profiles.json). We reprice recorded counts. Proxy overhead, retries and invoices are outside this estimate. The estimated saving versus always large is **6.97%** (95% interval 5.83–8.16%). The paired judge-agreement difference is −0.43 percentage points (−1.49 to +0.64). That interval permits both a small improvement and a loss.

Across 101 thresholds, the lowest projected costs retaining 90%, 95%, 99% and 100% of the always-large **preference score** were $0.465, $0.522, $0.565 and $0.609. Those are exploratory choices on the same sample. No threshold was deployed. The saved router's live traffic mix may differ substantially.

## 2. Similar words, different meanings

We shuffled the local PAWS test split with seed 42 and selected 512 pairs. The filter excludes shared normalized sentences within the sample and matches against PAWS train/dev, training groups, pair files and router queries. It cannot rule out common templates or earlier model exposure. There are 230 equivalent and 282 non-equivalent pairs. These are supplied candidates, outside the retrieval pipeline.

The simulation uses the saved base floor 0.82, risk offset 0.05 × risk, text guards and a 0.9999 cross-encoder cutoff. Nonidentical candidates require verification even at the upper threshold. The alternate embedding uses the same cutoff without retuning. A rejected candidate costs one hypothetical large call at the [historical mean](../research/pilot_03/profiles.json). The curve omits local compute costs.

| Policy | Accepted | Wrong / accepted | Equivalent pairs recovered |
|---|---:|---:|---:|
| Adaptive, guarded and verified | 144 | 39 / 144 | 105 / 230 |
| Fixed floor, guarded and verified | 145 | 39 / 145 | 106 / 230 |
| Replace MiniLM with BGE | 146 | 39 / 146 | 107 / 230 |
| Remove text guards | 159 | 44 / 159 | 115 / 230 |
| Remove verifier | 414 | 217 / 414 | 197 / 230 |
| Cosine only at 0.82 | 501 | 274 / 501 | 227 / 230 |
| Cosine only at [development F1 optimum](../research/pilot_03/similarity_baseline.json) 0.64 | 512 | 282 / 512 | 230 / 230 |

The full rule accepted an incorrect pair on **7.62% of requests** (5.47–10.16%) and **27.08% of hits** (20.00–34.59%). Equivalent-pair recall was 45.65% (39.34–52.32%). Risk adjustment cost one correct hit with no error reduction here. Maximizing development F1 on 25,449 pairs gave poor protection on PAWS.

The raw cross-encoder ranked pairs best with AUROC 0.813 (0.774–0.847), followed by minimum bidirectional NLI entailment 0.685 (0.639–0.730), MiniLM cosine 0.662 (0.612–0.708) and BGE cosine 0.623 (0.572–0.671). A high ranking score does not guarantee a safe operating point. On PAWS item **3325**, the location of a health center and the community it serves are confused. Cosine was 0.99183 and the verifier scored 0.99997. The guard allowed it. Thirty-four of the 39 incorrect matches had cosine at least 0.95.

## 3. Cache effects through the API

[The workload](demo.py) generates 24 groups from four templates covering multiplication, letter case, addition versus subtraction, and Python min/max. Each group contains a seed, a paraphrase, a changed question and a repeat in that order. All 11 arms start with fresh retrieval indexes and receive identical inputs. The experiment ran 1,056 local requests with 723 fixture calls, zero external generation calls and no component failure reported. Startup and the two invalid-request checks are outside the timed samples.

| Strategy | Hits / 96 | Incompatible hits | Incorrect answers | Local p95 |
|---|---:|---:|---:|---:|
| Full system | 39 | 0 | 0 | 247 ms |
| Always small | 0 | 0 | 0 | 23 ms |
| Always large | 0 | 0 | 0 | 23 ms |
| Random | 0 | 0 | 0 | 23 ms |
| Exact context and text key | 24 | 0 | 0 | 40 ms |
| Exact check after nearest retrieval | 18 | 0 | 0 | 61 ms |
| Unverified at 0.82 | 82 | 63 | 56 | 51 ms |
| Unverified at 0.64 | 92 | 84 | 69 | 49 ms |
| Verified with fixed floor | 39 | 0 | 0 | 245 ms |
| Router only | 0 | 0 | 0 | 41 ms |
| Fixed decision rule | 39 | 0 | 0 | 225 ms |

The full policy reused 24 paraphrases and 15 repeats. The hit fraction was 40.6% (35.4–45.8%). Median local time was 58 ms and p95 was 247 ms (241–250 ms). The fixed decision rule removes the small-tier hard-query override, and also changes when the router runs. Both variants gave the same hit counts here. The fixtures do not establish a benefit from cache-aware routing.

A pair is incompatible if it comes from a different group or crosses the contrast boundary. An answer is wrong if the returned string differs from the current reference. Reusing “yes” from a different question can still give a correct answer. At 0.64, incompatible hits were 84/92 (91.3%) and incorrect answers were 69/92 (75.0%), or 69/96 requests (71.9%). With zero hits the per-hit rate is undefined. The control providers always answer correctly, so the test isolates reuse errors. The report assigns a hypothetical cost per missed request using historical mean tier prices. Measured local timings include in-process request handling and exclude real provider latency.

## Uncertainty and release scope

Intervals use 2,000 percentile bootstrap draws with seed 42. Resampling units are queries for routing, pairs for PAWS and whole groups for the API. Comparisons reuse resample indices within each panel. The intervals condition on the stored scores and this particular workload. Four repeated templates provide limited diversity. Bootstrapping a sample with no errors always produces zero observed errors and gives no useful upper safety bound. See [release criteria](../release/EVALUATION.md) for independent evaluation and review requirements.
