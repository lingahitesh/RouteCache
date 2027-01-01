# Live concurrency comparison

The 50-request warm burst finished in 0.9475 seconds, down from 2.3614 seconds in the [original live test](../load_01/REPORT.md). Throughput rose **2.49×** and client p95 fell **61.2%**. All 130 answers matched the expected short answers in each run. The new integer addition check recovered five equivalent questions, cutting Groq calls from 60 to 55.

## Client measurements

Each cell shows the original measurement followed by the rerun. Durations include connection and queue delays. Throughput counts successful responses per second of burst time.

| Phase | Median (ms) | p95 (ms) | Requests/s | Peak in app | Groq calls |
|---|---:|---:|---:|---:|---:|
| Cold, 50 | 2,554 → 2,202 | 3,105 → 2,810 | 12.50 → 17.13 | 42 → 32 | 50 → 50 |
| Serial, 5 repeats | 35 → 16 | 42 → 18 | 28.10 → 60.40 | 1 → 1 | 0 → 0 |
| Warm, 10 | 319 → 166 | 417 → 195 | 23.78 → 50.34 | 8 → 4 | 0 → 0 |
| Warm, 50 | 1,491 → 630 | 2,291 → 889 | 21.17 → 52.77 | 8 → 6 | 0 → 0 |
| Mixed, 15 | 847 → 346 | 1,634 → 857 | 9.13 → 17.38 | 11 → 6 | 10 → 5 |

The 50-request warm phase required no provider calls in either run. The cold burst involved 50 live generations in each run, so provider variability also affects its timings. The mixed burst delivered 90.4% higher throughput while making half as many provider calls.

## Decisions and checks

- Both runs used identical ordered prompts, system messages and burst sizes. The router threshold stayed at 0.25, the recorded router scores matched, and shadow tuning applied zero threshold changes.
- All 70 exact repeats hit the cache. All 55 new questions missed. The only five changed outcomes were the addition paraphrases. Each moved from a rejected candidate to a verified hit via the deterministic `integer_addition` rule. Its score of 1 denotes a rule match.
- Cache reuse rose from 70/130 (53.85%) to 75/130 (57.69%). No incorrect reuse was observed. All five changed-operand cases triggered the number mismatch guard, and all 25 country-context checks passed.
- The rerun used **188 of 200** budgeted requests. These comprised 130 chat requests, two readiness checks, one metrics request and 55 successful GPT-OSS-20B calls. There were no retries, fallbacks or component failures. The 120B model received no traffic. Peak provider concurrency was eight.
- The service was ready before and after testing. All 130 distinct response IDs matched both SQLite and the JSON request log. SQLite passed its integrity check and recorded 55 cache entries with 75 reuses.

## Limits

The benchmark released 50 client tasks together. At most 32 requests overlapped inside the server in the cold burst and six in the warm burst. Faster completion can reduce overlap. This test does not establish sustained capacity at 50 active server requests.

For 50 warm requests, median application time fell from 97.7 to 7.1 ms, while the median per-request gap between client and application timers fell from 1,446 to 624 ms. The remaining gap includes work outside the timed handler. The client and server shared an event loop, so these data cannot separate client scheduling, admission delays, logging and delivery. A separate load-generator process with established connections would help isolate those costs.

This comparison uses one burst per phase in each live run. The short arithmetic and capital-city prompts exercise cache behavior under contention. They do not measure general answer quality. The [offline replay](../offline_load_01/REPORT.md) measures the handler alone and has a different timing boundary.

## Evidence

Both runs used the [same benchmark](../../../eval/load_benchmark.py) with a single Uvicorn worker on loopback, a fresh database, provider replay disabled, four OpenMP and MKL threads, and one OpenBLAS thread. The run directories are `eval/results/load_01` and `eval/results/load_02`.

- [Phase comparisons and percentage changes](comparison.csv)
- [Paired request timings, answers and decisions](requests.csv)
- [Rerun summary](summary.json)
- [Rerun provider attempts](attempts.json)
