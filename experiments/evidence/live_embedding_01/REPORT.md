# MiniLM on live provider traffic

Retrained MiniLM served five additional correct paraphrases and lost no hits. Both runs returned the same 400 answers. The result supports a larger trial with an independent index. It is too small to establish a production wrong-hit rate below 2%.

[Per-request decisions](decisions.csv) · [Live totals](comparison.json) · [Candidate ranking](candidate_ranking.json) · [Fixed-seed ranking](seed_ranking.json) · [Earlier offline study](../semantic_ranking_01/REPORT.md)

## Live results

| Measure | Original MiniLM | Retrained MiniLM |
|---|---:|---:|
| All cache hits | 112/400 (28.00%) | 117/400 (29.25%) |
| Verified paraphrase hits | 49/160 (30.63%) | 54/160 (33.75%) |
| Close paraphrases | 45/80 | 45/80 |
| Looser paraphrases | 4/80 | 9/80 |
| Repeated seed questions | 63/80 | 63/80 |
| Hits on changed questions | 0/80 | 0/80 |
| Hits on first seed requests | 0/80 | 0/80 |
| Wrong answers or mismatched sources on semantic hits | 0/49 | 0/54 |
| Reference accuracy | 399/400 (99.75%) | 399/400 (99.75%) |
| Provider generation attempts | 288 | 283 |
| Independent source checks | 103 | 103 |
| Total provider attempts | 391 | 386 |
| Estimated cost including source checks | $0.014382 | $0.014272 |
| Median request time | 395 ms | 384 ms |
| 95th percentile | 897 ms | 840 ms |
| Entries at end | 207 | 203 |

All 777 provider attempts returned HTTP 200. Each miss had one generation and each hit had none. The five saved generations were small-model calls. Large-model generations stayed at 57. Costs use the application's configured rates. Timing includes in-process request handling and live provider latency. The runs happened sequentially, so these timings cannot establish a speedup.

The only answer error in either run was `changed_54`. Both missed the cache and generated “t” for the last letter of “mustard” instead of “d”. Answer grading used the prewritten short-answer references with formatting normalization. Source matching used the question groups. These are automated scores on authored traffic, without human review.

## Does the score separate matches from mismatches?

| Comparison | Original AUROC | Retrained AUROC | Paired difference, 95% interval |
|---|---:|---:|---:|
| Actual candidates for 240 probes | 0.689 | 0.817 | +0.128 [0.064, 0.207] |
| Same candidate in both runs, 220 probes | 0.675 | 0.817 | +0.141 [0.072, 0.227] |
| Fixed question pairs, 240 probes | 0.573 | 0.716 | +0.144 [0.085, 0.226] |

The live measure asks whether higher cosine scores identify candidates with the same intent. It includes misses, blocked candidates and hits. Each run scored its own retrieved candidate. The original found a compatible candidate on 115 of 160 paraphrases and the retrained model found one on 120. All 80 changed requests were incompatible. The second row restricts the comparison to identical retrieved texts to hold labels fixed. This subset depends on retrieval and can be easier than unseen traffic.

The fixed diagnostic compares each paraphrase and changed question with its designated seed, including seeds the live policy declined to store. Both encoders ranked the intended seed first for all 160 paraphrases among 80 seeds. At 0.82, 131 versus 137 paraphrases cleared the floor, as did 57 versus 50 changed questions. The live result above 0.8 does not extend to this harder pairing test. Keeping verification and the other safeguards matters.

## Where the five extra hits came from

| Probe | Task | Original cosine | Retrained cosine | Original reason for miss |
|---|---|---:|---:|---|
| free_02 | 427 + 134 | 0.836 | 0.885 | Below effective floor |
| free_03 | 894 + 257 | 0.825 | 0.895 | Below effective floor |
| free_04 | 953 + 362 | 0.804 | 0.869 | Below effective floor |
| free_08 | 28 percent of 2150 | 0.843 | 0.900 | Below effective floor |
| free_17 | Python string indexing | 0.862 | 0.909 | Source minimum of 0.90 |

All five retrieved the same seed in both runs. The four arithmetic scores cleared even the original request floor of 0.853 after retraining. The Python score cleared the source minimum. DeBERTa approved all five. The automatic tuners also adapted independently, so this is evidence of improved similarity rather than a replay of every policy decision under frozen state.

Both arms retained the same 63 seed questions. Among 106 remaining retrained paraphrase misses, 88 recorded a candidate conflict, 13 were rejected by the verifier and 5 fell below the floor without a conflict. The largest conflict categories were source similarity (32) and entity mismatch (29). Inspect those cases with fresh examples before considering any policy change.

## Trial design and limitations

- The [workload](../../live_embedding_cases.py) uses 80 new groups across 20 template families with English and Hinglish questions. Each run used 320 distinct questions and 80 exact repeats. Five phases covered seeds, close rewrites, loose rewrites, changed intent and repeats. Questions were shuffled within each phase using the same seed. These are generated test requests sent through the real application and provider, not organic user logs.
- The [runner](../../live_embedding.py) used separate processes, empty SQLite databases, FAISS indexes, provider recordings and tuning histories. Four requests ran at a time through the in-process FastAPI client with replay disabled. The original ran first. Only cache retrieval switched to the experimental encoder. Production settings and indexes were left alone.
- Both routers used the original all-MiniLM-L6-v2, the same trained router file and a threshold of 0.25. All 399 pairs with scores in both runs agreed exactly. Both tuners started in auto at 0.82 and 1.00. The original low threshold moved to 0.8383 then 0.8463. The retrained run moved to 0.8335. Both high thresholds stayed at 1.00. Effective per-request thresholds differed on 244 requests, including 84 paraphrases.
- The [analysis](../../live_embedding_scores.py) uses 5,000 paired bootstrap draws of the 20 template families. The paraphrase hit-rate gain was 3.125 percentage points with a 95% interval from 0 to 7.5 points. Three gains came from the same addition template. A wider mix is needed to confirm the magnitude.
- Even assuming independent hits, zero errors in 54 semantic hits gives a one-sided exact 95% upper bound of 5.4% (1 − 0.05^(1/54)). Shared templates limit that assumption. The next validation should use more independent semantic hits with human-reviewed answers. Exact repeats do not count toward that sample.

## Reproduction

From the repository root with the trained export available, choose an unused output directory. The live command uses paid provider calls, capped at 500 attempts per arm. The remaining commands run locally. Publication creates a new evidence directory named after the run.

```powershell
$run = "eval/results/live_embedding_02"
.\.venv\Scripts\python.exe -B -m experiments.live_embedding $run live
.\.venv\Scripts\python.exe -B -m experiments.live_embedding_scores $run similarity
.\.venv\Scripts\python.exe -B -m experiments.live_embedding_scores $run summarize
.\.venv\Scripts\python.exe -B -m experiments.live_embedding_scores $run publish
```

In the decision table, `source` identifies the retrieved question, including rejected candidates. `sim` is its live cosine, `fixed_similarity` uses the designated seed, `p` is the router score and `wall` is measured in milliseconds. Raw databases and indexes remain local under `eval/results/live_embedding_01/{original,retrained}/`.
