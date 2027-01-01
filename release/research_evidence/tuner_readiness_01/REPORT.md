# Step 5 · Tuner readiness

**Recommendation — keep shadow mode.** The current proposal produced no additional correct reuses across 784 development pairs. Switching modes on the existing database would start from older manual thresholds, and the configured canary has no dataset. The router stayed at 0.25, the tuner stayed in shadow, and no provider requests were made.

## What a switch would do

Automatic tuning can adjust the cache similarity boundaries. It does not train the router, change the verifier checkpoint or learn factual correctness from the returned answers.

| Scenario | Base low | Base high | Meaning |
|---|---:|---:|---|
| Current serving policy | 0.820 | 1.000 | Configured shadow values before risk adjustment |
| Current shadow proposal | 0.815 | 1.000 | Forced preview on a temporary copy, never applied |
| Auto startup with this database | 0.847 | 0.930 | Last applied manual entry, 1 December 2026, history ID 2 |
| One simulated step from that entry | 0.842 | 0.948 | Same 304 observations held fixed, no live changes |

[Startup logic](../../../app/tuning/tuner.py) restores the most recent applied record in auto mode. [The database lookup](../../../app/tuning/store.py) includes manual entries. The two latest shadow records both proposed 0.815 and 1.000 and neither was applied. Startup restoration happens before a new proposal or canary check. A normal startup resets the observation cursor, so the simulated step is a sensitivity test, not a prediction of when or how the next retune will run.

**Canary coverage.** The configuration has `use_canary=true` and `canary_path=null`. [The wiring](../../../app/tuning/wiring.py) returns no canary in this case and also continues without one after a load error. Even when available, the current check only evaluates loosening. It blocks a proposal if the candidate wrong rate exceeds the larger of the current rate and 2%. An unchanged rate above 2% can pass. The check uses fixed thresholds and assumes large-tier provenance.

## Development replay

The test used the local MiniLM embedder, current trained verifier at 0.9999, current text guards and adaptive thresholds. Each cell gives **incompatible pairs / accepted pairs**. These are supplied candidates, with no retrieval or provider generation. The replay assumes compatible context, freshness and large-tier provenance. Pair incompatibility and wrong generated answers are separate outcomes.

| Development sample | Configured | Shadow proposal | Auto startup | Simulated next step |
|---|---:|---:|---:|---:|
| Historical log batch 2, 272 | 0 / 87 | 0 / 87 | 0 / 80 | 0 / 81 |
| PAWS, 256 | 16 / 67 | 16 / 67 | 16 / 67 | 16 / 67 |
| QQP, 256 | 12 / 64 | 12 / 64 | 11 / 61 | 12 / 62 |
| Total verifier checks required | 407 | 410 | 384 | 387 |

The current proposal left every accepted set unchanged. Restoring the manual settings lost seven correct reuses in the log sample and removed two correct and one incorrect reuse on QQP. The PAWS results were unchanged. In the separate fixed-threshold canary replay, the QQP wrong rate increased from 11/61 to 12/62 on the simulated step from the saved settings. A QQP-only canary would have blocked that step. The current service has no such check configured.

Log batch 2 includes 61 pairs sharing a query with batch 1 and seven sharing a query with the checked training files. Even treating the 87 accepted pairs as independent, the one-sided 95% Wilson upper bound for zero observed errors is 3.02%. PAWS and QQP are separate stress samples drawn from the development file with seed 42. Their error rates cannot be used to estimate deployment prevalence. No evaluation or test pairs entered the optimizer.

## How much evidence supports the proposed change?

- The main database contains 888 requests through 20 December 2026, 224 cache hits and no rows in the answer-level wrong-hit label table. There are 178 live verifier observations, 126 offline development observations and 25 excluded legacy rows. The weighted effective sample size across the 304 eligible observations is 136.9. The later [live load test](../load_02/REPORT.md) used its own database. Its 15 tuner observations were left separate.
- Of 178 live observations, 176 were verifier checks and two were below-boundary explorations. None were sampled direct hits. Each exploration receives 20 times the weight of an ordinary verifier check. Removing both changes the lower proposal from 0.815 to 0.8206, reversing its direction. Removing either alone leaves it at 0.815.
- The optimizer reports a violation at similarity 0.96 using 47 observations, including 11 negative labels. Its weighted negative rate is 25.65% and its one-sided lower bound is 13.66%. This tests the hypothetical reuse of every candidate above that cutoff. Serving still verifies nonidentical candidates, so the diagnostic is not an observed wrong-answer rate. There were no eligible observations at similarity 1.0 or above.
- The earlier human review of the harder workload found five incorrect answers among 14 warm hits and zero incompatible hits. The cache repeated incorrect original answers. A similarity threshold cannot correct those answers. Neither these grades nor the easier pilot's grades were imported into the tuning store.

## Conditions for reconsidering auto mode

1. Make the starting thresholds explicit and test restart and rollback on an isolated copy. Preserve the existing history. Verify that an old manual row cannot silently replace the approved starting values.
2. Require a working, versioned development canary before allowing changes. Test missing data, load failures and an already unsafe baseline. Check coverage and absolute error limits alongside the existing relative comparison.
3. Collect fresh direct-hit and near-boundary audits under the current policy. Review both question compatibility and cached-answer correctness independently. Keep the final evaluation separate. Under the current Wilson calculation, 133 independent hits with zero errors is the mathematical minimum to get below 2% for one prespecified population. Correlated queries, weighted labels and threshold selection require additional evidence.
4. Replay successive shadow windows on fresh data. Look for a stable improvement in correct reuse or cost at acceptable latency and error rates, then validate a bounded rollout and rollback before enabling automatic writes.

## Reproduction and checks

The [snapshot replay](replay.py) read the idle database and used a disposable copy for the forced shadow proposal. [The pair replay](check_pairs.py) evaluated the four frozen threshold pairs locally. It also ran the project's fixed-threshold canary independently for comparison. The 82 targeted tuning, calibration, canary, configuration and cache normalization tests passed. A before-and-after digest matched for 491 checked paths, including the main database, its WAL, router weights, configuration and historical evidence.

- [Shadow proposals and sensitivity](shadow.json)
- [Fixed and adaptive pair checks](development/pairs.json)
- [Threshold optimization](../../../app/tuning/optimizer.py)

From the repository root, with the original inputs available, use fresh output paths. These commands run offline and refuse to overwrite their outputs.

```powershell
.\.venv\Scripts\python.exe -B release/research_evidence/tuner_readiness_01/replay.py --output eval/results/shadow_preview_02.json
.\.venv\Scripts\python.exe -B release/research_evidence/tuner_readiness_01/check_pairs.py --output eval/results/shadow_pairs_02
```
