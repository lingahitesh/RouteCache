# Step 5.1 · Automatic threshold checks and rollback

**Keep the service in shadow mode.** The new checks prevented an old manual setting from taking effect and blocked the current proposal in the [snapshot replay](validation.json). The router threshold stayed at 0.25. The replay ran only on a temporary SQLite copy and made no provider calls.

## Restart and rollback

The copy contained a previous manual entry of 0.847 and 0.930. An isolated automatic tuner started at the configured 0.820 and 1.000 instead. After an operator reset, a second instance remained paused at that baseline. The live database and its history stayed untouched.

Only a matching automatic approval can be restored. The service checks its thresholds, configuration, development canary fingerprint and review history. A failed active check returns to the configured baseline and records a pause. A rejected proposal alone leaves the current thresholds intact. The [operator guide](../../../docs/TRAINING_AND_TUNING_GUIDE.md#automatic-changes-and-rollback) covers reset and resume.

## Baseline checks

This replay used the [original Step 5 fixed-threshold counts](../tuner_readiness_01/development/pairs.json) to test admission at the configured baseline. It did not recompute embeddings, select a new dataset or use held-out results to tune parameters.

| Evidence | Incompatible / accepted | One-sided 95% upper bound | Decision |
|---|---:|---:|---|
| No configured canary | — | — | Blocked, missing data |
| Historical log batch 2 | 0 / 88 | 2.98% | Blocked, insufficient evidence |
| PAWS development sample | 16 / 67 | 33.36% | Blocked, exceeds 2% |
| QQP development sample | 12 / 64 | 27.98% | Blocked, exceeds 2% |

The earlier adaptive-policy replay accepted 87 historical log pairs. The fixed canary accepts 88 because it omits per-request adjustments. These results describe pair compatibility among supplied candidates. The stress samples do not estimate production error rates.

With a deliberately idealized canary returning zero errors on 200 acceptances, the proposed floor of 0.815 still failed. Removing the two observations sampled at 5% reversed the direction of movement. The synthetic canary isolates this check and provides no evidence of deployment safety.

## Reproduction

Run [replay.py](replay.py) from the project root with the original idle database and a new output path.

```powershell
.\.venv\Scripts\python.exe -B release/research_evidence/tuner_safety_01/replay.py --output eval/results/safety_replay_02.json
```

[Regression tests](../../../tests/test_auto_safety.py) cover automatic admission, persistence and rollback. A future rollout still needs fresh, independent direct-hit and boundary reviews, stable results over successive shadow windows, and an observed benefit before activation.
