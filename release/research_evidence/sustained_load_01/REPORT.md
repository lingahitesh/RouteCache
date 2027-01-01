# Sustained HTTP load with a simulated provider

One Uvicorn worker served short integer addition requests. A separate client process maintained a fixed population of workers, each sending its next request as soon as the previous response arrived. The handler used the local cache, router and verifier and the usual eight provider slots. A deterministic local response replaced the remote call. No paid provider requests were made.

## Results

| Clients and workload | Simulated call | Correct / completed | Correct per second | Client p95 | Open requests, min–peak | Time with ≥50 open |
|---|---:|---:|---:|---:|---:|---:|
| 50 warm | 250 ms, unused in window | 2,546 / 2,546 | 42.43 | 3.64 s | 0–10 | 0 s |
| 80 mixed | 250 ms | 1,412 / 1,412 | 23.53 | 9.92 s | 0–12 | 0 s |
| 80 mixed | 2 s | 448 / 448 | 7.47 | 19.97 s | 34–80 | 54.12 s |
| 80 mixed, dedicated pools | 2 s | 480 / 480 | 8.00 | 21.96 s | 32–80 | 57.51 s |
| 80 cold, dedicated pools | 2 s | 240 / 240 | 4.00 | 25.06 s | 34–80 | 58.95 s |

![Duration at each level of request overlap](overlap.png)

The cold run averaged 79.12 open requests. The count reached at least 50 for 98.25% of the minute in aggregate. The longest uninterrupted stretch was 11.80 seconds. At four completions per second and 25.06 s client p95, the backlog reflects waiting for limited provider slots. No condition held 50 open requests continuously for the full minute. These measurements cannot establish sustained capacity with a real provider.

With independent pools the slower mixed workload had 3.39 additional seconds above the target, while p95 grew by 1.99 seconds. A single run per condition cannot establish how much of the difference came from client pooling.

## Measurement

Each run started with an empty database and a readiness check. Runs 01–03 seeded 50 sums sequentially. Run 01 measured warm traffic then mixed traffic. Runs 02 and 03 measured mixed traffic alone. Mixed clients alternated known sums with fresh ones. Run 04 used a new sum on every request without seeding. Runs 03 and 04 gave each client its own connection pool. The earlier clients shared a pool sized to the number of clients.

Each phase allowed five seconds for startup, measured for 60 seconds and drained outstanding work. Counts, rates and nearest-rank client latencies use responses completed within the timed window. Overlap integrates all request intervals intersecting that window from ASGI entry through final response body, including queue time. Client-side waiting before admission is outside this count. Pooling, scheduling and local overhead can all influence results. Each condition ran once.

All 5,126 timed completions were correct. All 6,105 request IDs including seed, startup and drain traffic matched between SQLite and the JSON logs. All four databases passed integrity checks. The router threshold stayed at 0.25, tuning stayed in shadow mode and no automatic updates were recorded. [Measurements and source hashes](measurements.json) include the time spent at each overlap level. The [earlier live burst](../load_02/REPORT.md) and [offline handler replay](../offline_load_01/REPORT.md) have different workloads and timing boundaries. These sustained runs do not estimate a before-and-after speedup.

## Reproduction

Choose fresh directories. The [load runner](../../../eval/sustained_load.py) refuses to replace prior results. The [plot script](plot.py) reads the saved summaries.

```powershell
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
.\.venv\Scripts\python.exe -B -m eval.sustained_load --output eval/results/new_shared_250
.\.venv\Scripts\python.exe -B -m eval.sustained_load --output eval/results/new_shared_2000 --mixed-only --provider-ms 2000
.\.venv\Scripts\python.exe -B -m eval.sustained_load --output eval/results/new_dedicated_2000 --mixed-only --provider-ms 2000 --dedicated
.\.venv\Scripts\python.exe -B -m eval.sustained_load --output eval/results/new_cold_2000 --cold-only --provider-ms 2000 --dedicated
.\.venv\Scripts\python.exe -B release/research_evidence/sustained_load_01/plot.py --output eval/results/new_overlap.png
```
