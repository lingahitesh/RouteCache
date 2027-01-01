# RouteCache concurrent load test

In one local run, all 130 chat requests returned HTTP 200 and the expected answer. Launching the same 50 questions against a warm cache reduced burst duration from 4.00 s to 2.36 s and removed all 50 provider calls. The highest measured overlap was 42 requests inside the application. **Capacity for 50 simultaneously active server requests remains unverified.**

## Measured results

| Phase | Chat requests | Launched together | Peak in app | Cache hits | Groq attempts | Client p50 | Client p95 | Burst duration | Successful requests/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty cache | 50 | 50 | 42 | 0 | 50 | 2,554 ms | 3,105 ms | 4.002 s | 12.50 |
| Serial repeats | 5 | 1 | 1 | 5 | 0 | 35 ms | 42 ms | 0.178 s | 28.10 |
| Warm cache | 10 | 10 | 8 | 10 | 0 | 319 ms | 417 ms | 0.421 s | 23.78 |
| Warm cache | 50 | 50 | 8 | 50 | 0 | 1,491 ms | 2,291 ms | 2.361 s | 21.17 |
| Mixed | 15 | 15 | 11 | 5 | 10 | 847 ms | 1,634 ms | 1.643 s | 9.13 |

Throughput is the number of successful responses divided by the elapsed time for that phase. The 50-question warm burst delivered **1.69 times the throughput** of the cold burst and reduced client p95 by **26.2%**. These are single bursts, so the rates do not establish sustained capacity. The five serial questions were the country subset only.

## Correctness and integrity

- All 70 exact repeats were cache hits. All 25 country requests returned the capital specified by their own context, including 20 repeats of the same question with five different system messages.
- All five new arithmetic questions in the mixed burst triggered the number mismatch guard. None reused another question's answer.
- All five arithmetic paraphrases matched the intended candidates, but the verifier rejected every pair. For example, “What is 101 plus 12?” and “What is the sum of 101 and 12?” scored 0.000095. Scores ranged from 0.000095 to 0.000483 against the configured 0.9999 cutoff. This cost five extra calls. All five answers were correct. This one template cannot establish a general rejection rate.
- All 130 distinct response IDs matched both the SQLite and JSON logs. SQLite passed its integrity check. The cache held 60 entries with 70 recorded reuses. The service was ready before and after the bursts. Shadow tuning logged 10 observations and no threshold changes.
- All 60 Groq attempts returned HTTP 200 using GPT-OSS-20B. Peak provider concurrency was eight. There were no retries, fallbacks or reported component failures. The 120B path and successful verified reuse were untested.

## Interpreting latency

In the 50-question warm burst the median application timer was 98 ms. The median client time was 1,491 ms. The median of the per-request differences was 1,446 ms. The internal timer excludes some work such as waiting before the handler starts and delivering the response. Client and server shared an event loop. These measurements cannot separate server queueing, client scheduling and transport time.

A useful follow-up is to run the load generator in a separate process with established connections, measure time before the handler starts, and repeat the bursts. Include more arithmetic paraphrase families and near misses in an offline verifier check before considering any threshold changes.

## Method and evidence

One Uvicorn worker served HTTP on Windows loopback using a new SQLite database, a separate recording directory and local model files. Models were initialized before timing. The router used its existing 0.25 threshold and tuning remained in shadow mode. No routes were forced. Provider replay was disabled. The process used Python 3.14.5, Uvicorn 0.54.0 and HTTPX 0.28.1 with OMP and MKL thread limits of four and OpenBLAS set to one thread.

The empty-cache burst contained five country contexts and 45 sums. The same questions were reused for the 50-request warm burst. The mixed phase interleaved five exact repeats, five equivalent rewordings and five new sums. Checks compared stripped, case-insensitive answers to known city names or integers. This tests short-answer behavior under contention. It does not measure open-ended answer quality.

Each burst released its client tasks together. Peak overlap counts requests from application entry through the final response body, excluding subsequent background work. Client timings include connection and queue delays. Percentiles use nearest rank. The harness waited for background work between phases.

The budget covered 130 chat requests, two readiness checks, one metrics request and 60 external attempts, **193 of 200 total**. Both model tiers shared one provider allowance of 67 including retries and fallbacks.

- [Aggregate measurements](summary.json)
- [Per-request timings, answers and decisions](requests.csv)
- [Provider transport attempts](attempts.json)
- [Benchmark source](../../../eval/load_benchmark.py)

The full local run is under `eval/results/load_01/`. The benchmark requires an explicit `--live` flag and a new output directory. Running it again would use a new provider budget.
