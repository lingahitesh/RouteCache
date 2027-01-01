# RouteCache evaluation • 27 December 2026

The current policy rejected the original Q/q counterexample. Its main weakness
on this workload was missed reuse, particularly on Hinglish questions. The
pilot reused only six correct candidates. The descriptive one-sided 95%
Wilson upper bound for the error rate was **31.08%**, well above the 2% target.

The [29 December live comparison](../release/EVALUATION.md#live-comparison)
reports all nine passes separately. The figures and projections below describe
the earlier offline study.

## Measured locally

These checks used the local router, risk policy and trained verifier with
supplied large-tier candidates. They measure reuse against the supplied labels.
No model generated an answer. The pilot repeats questions that informed a
repair, and the synthetic stress labels still need human review.

| Candidate set | Pairs | Equivalent reused | Different rejected | Recall | Grouped 95% interval |
|---|---:|---:|---:|---:|---:|
| Diagnostic pilot | 48 | 6/24 | 24/24 | 25.0% | 8.3–41.7% |
| Hinglish | 240 | 5/120 | 120/120 | 4.2% | 0–12.5% |
| Adversarial | 25 | 2/3 | 22/22 | 66.7% | Too few positive examples |

Recall is the fraction of equivalent pairs accepted. Percentile intervals use
10,000 bootstrap resamples of the 24 pilot groups or the 24 Hinglish template
families, with seed 42. They describe variability within these sets. The
sets have different class balances and should be reported separately.

![Outcomes for the 48 supplied pilot candidates](pilot_03/pair_outcomes.png)

- **Case sensitivity.** The embedding similarity for Q versus q was 1.0 and
  the raw DeBERTa score was 0.999988. The case guard rejected the candidate
  before verification. The raw score comes from a separate diagnostic pass.
- **Hinglish.** All five accepted paraphrases came from Python slicing.
  Entity checks rejected 64 equivalent pairs, time checks 15, negation and
  units 10 each, numbers 5. The other 11 were below the similarity threshold.
  Review these false rejections before considering a change to the verifier.
- **Local timing.** Median and p95 candidate decision times were 61.7 and
  399.5 ms. The first verifier call took 23.18 seconds. The 18 subsequent
  calls had a median of 214.7 ms and p95 of 308.8 ms. These component timings
  exclude HTTP and provider generation.

[Pair metrics](pilot_03/pair_metrics.json) · [Category table](pilot_03/categories.csv) ·
[Per-pair scores](pilot_03/pair_scores.jsonl) · [Timing](pilot_03/offline_summary.json)

### Verifier comparison

Raw ranking AUROC, evaluated on every candidate including guard rejections.

| Set | MiniLM cosine | Bidirectional MiniLM NLI | Trained DeBERTa |
|---|---:|---:|---:|
| Pilot | 0.101 | 0.476 | 0.958 |
| Hinglish | 0.584 | 0.673 | 0.925 |
| Adversarial | 0.439 | 0.909 | 1.000 |

The NLI score is the lower of the two directional entailment probabilities.
AUROC measures ranking across thresholds. It does not measure answer quality
or validate a deployment threshold. The adversarial set has just three
positives. The pilot deliberately pairs near-identical negatives with more
loosely phrased positives, which explains the poor cosine ranking.

### Development baseline

A separate similarity-only baseline tested 51 cosine cutoffs from 0.50 to
1.00 on 25,449 development pairs. None met the 2% upper-bound criterion
with at least 20 accepted pairs. The best development F1 was 0.659 at 0.64.
That cutoff accepted all 48 pilot candidates, including all 24 negatives.
It accepted 70 wrong pairs out of 155 on Hinglish and 20 out of 22 on the
adversarial set. This exploratory comparison cannot substitute for an
independent holdout. The deployed thresholds were unchanged.

The [development sweep](pilot_03/development_frontier.csv) reports errors
per request and per hit. Its cost model assumes every rejected pair incurs
one average large-model call. It excludes retrieval and compute costs.
[Threshold selection details](pilot_03/similarity_baseline.json)

## Simulated baseline comparison

Each strategy received the same ordered 72 prompts twice. The replay used
local embeddings, an in-memory FAISS index and model routing. It stored the
originating question ID in place of a generated response. Each simulated
miss succeeded. Each strategy started empty and kept its own state across
passes. The warm pass repeats the entire sequence. All questions share one
context, with no concurrency, expiry, retries, persistent writes or fallback.

| Strategy | Initial hits | Initial small / large calls | Initial mismatched hits | Warm hits | Warm mismatches | Estimated initial USD |
|---|---:|---:|---:|---:|---:|---:|
| Full policy | 6 | 49 / 17 | 0 | 64 | 0 | 0.02368 |
| Always small | 0 | 72 / 0 | 0 | 0 | 0 | 0.01794 |
| Always large | 0 | 0 / 72 | 0 | 0 | 0 | 0.04856 |
| Random, seed 42 | 0 | 42 / 30 | 0 | 0 | 0 | 0.03070 |
| Exact text only | 0 | 54 / 18 | 0 | 72 | 0 | 0.02560 |
| Unverified cosine at 0.82 | 38 | 25 / 9 | 22 | 72 | 22 | 0.01230 |
| Verified with fixed thresholds | 6 | 49 / 17 | 0 | 64 | 0 | 0.02368 |
| Router only | 0 | 54 / 18 | 0 | 0 | 0 | 0.02560 |

A mismatch is reuse outside a labelled equivalence group. Rows without
hits have no measurable wrong-hit rate. The unverified replay uses the
configured lower cutoff without guards. It is separate from the F1-selected
candidate baseline above. Exact text matching uses an independent key lookup.
The full policy uses nearest-neighbour retrieval and verification, which
can reject repeated prompts. The results do not establish an adaptive-risk
advantage. A stronger experiment should vary workload order and query mix.

[Replay decisions](pilot_03/replay.jsonl) · [Baseline estimates and conditional intervals](pilot_03/simulated_baselines.json)

## Planning estimate for the five-pass live run

**Estimated $0.119 for 290 successful model calls across 360 proxy requests.**
The five passes are the full policy twice, always small, always large and router
only. The simulated first-pass cost is 51.2% below always-large under these
assumptions. This is a projection. No provider invoice, live answer accuracy,
HTTP latency or observed savings are available.

The model uses [Groq list prices](https://console.groq.com/docs/models) of
$0.17/$0.36 per million input/output tokens for GPT-OSS-20B and $0.33/$0.71
for GPT-OSS-120B. Recheck account rates before a live run. Historical means
came from 1,334 small and 1,288 large recorded responses with explicit usage
and replay disabled. They averaged 639 and 897 output tokens respectively.
The actual pilot requests often ask for very short answers. Summed historical
mean model times project about 509 seconds of provider work, excluding local
overhead, throttling and retries. These figures are neither a spending cap
nor a completion-time guarantee. Bootstrap intervals hold prices and token
profiles fixed and resample the 24 replay groups without rebuilding the cache.

[Aggregate usage](pilot_03/profiles.json) · [Planning assumptions](pilot_03/estimate.json) ·
[Source fingerprints](pilot_03/sources.json) · [File checksums](pilot_03/sha256.json)

## What remains

1. Review the reference keys and the naturalness and direction of the stress
   questions. Preserve the original pilot as development evidence.
2. Freeze a separate group-disjoint workload before scoring. For a one-sided
   95% Wilson upper bound of 2%, even zero errors require at least 133
   independent accepted examples. Correlated repeats do not meet that requirement.
3. Repeat the nine-pass comparison on a larger workload with counterbalanced
   order and matched caches. Record usage, retries, failures and latency.
4. Independently review the AI grades and report paired group intervals. Reconcile
   provider billing and measure the live cost and error trade-off across thresholds.

5. Check remaining requirements against the [acceptance matrix](../release/EVALUATION.md).
   The interface supports a text-chat subset. Production isolation and broader
   API compatibility require separate implementation and validation.

See the [evaluation guide](../docs/FINAL_EVALUATION.md) for the commands.
