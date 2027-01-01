# Concurrent handler replay

With 50 concurrent warm requests, throughput increased from 33.4 to 186.6 requests/s and p95 fell by 82.5%. All five previously rejected addition paraphrases became verified cache hits. Both runs returned 215 correct short answers and made zero external calls.

| Workload | Handler p50, ms | Handler p95, ms | Requests/s | Encoder calls |
|---|---:|---:|---:|---:|
| Cold, 50, before | 1,847 | 1,897 | 26.1 | 150 |
| Cold, 50, after | 1,184 | 1,247 | 39.7 | 92 |
| Warm, 50, before | 1,283 | 1,483 | 33.4 | 100 |
| Warm, 50, after | 243 | 260 | 186.6 | 0 |
| Mixed, 15, before | 814 | 1,429 | 10.5 | 40 |
| Mixed, 15, after | 285 | 414 | 36.1 | 20 |

Warm values are medians of three bursts, calculated separately for each column. Cold and mixed values each come from one burst per version. All 50 handlers overlapped during each 50-request burst. The workload fits the new vector cache. A much larger working set or many unique inputs may see smaller gains.

## What changed

Previously, both cache lookup and routing encoded the same questions again on every warm burst. Each embedder now keeps up to 1,024 recent vectors keyed by a digest of the exact input. Simultaneous identical inputs share in-flight inference within that instance. The cache still checks context, expiry, provenance and the decision policy on every request. Neighbor metadata now comes from a batched SQLite query. The timing comparison measures the combined changes.

Before the fix, the verifier rejected all five pairs of the form “What is 101 plus 12?” and “What is the sum of 101 and 12?” despite matching the intended candidates. The new integer addition rule requires a complete supported question with the same literal operands in the same order. Its score of 1 is a deterministic match indicator. The API identifies this rule as `integer_addition`. More general wording still uses the trained verifier unless a parity check rejects it first.

The mixed burst changed from five direct hits and ten misses to five direct hits, five verified hits and five misses. Every changed-number case remained a miss. All other cache decisions and routes were unchanged. Recorded router scores matched, and the shadow tuner applied no changes. Both isolated databases passed SQLite checks and contained 215 unique request IDs each.

## Scope and reproduction

The [replay harness](../../../eval/offline_load.py) exercised the synchronous request handler with the local models and saved answers from [the initial live run](../load_01/REPORT.md). It substituted answers only at the provider boundary. Threads started at a barrier. Each phase measured handler entry to return, with background audits run between phases. These results exclude HTTP, server admission queues, model startup and provider latency. They cannot establish production throughput or the size of the earlier client-side delay.

The two runs used separate processes and new databases, four OpenMP and MKL threads and one OpenBLAS thread. The source was `eval/results/load_01/observations.jsonl`. Run `python -B -m eval.offline_load --output eval/results/another_offline_run` from the project root with a fresh output directory and the source present.

[Phase measurements and file hashes](comparison.json) cover the before and after runs. Raw records remain in `eval/results/offline_before_01` and `eval/results/offline_after_01`.
