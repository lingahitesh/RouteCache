# Functional requirements and evidence

This index covers all 39 mandatory functional requirements in the RouteCache specification. Each row names a way to inspect or reproduce the behavior. A narrower implementation or an offline measurement is identified explicitly. [Evaluation results](EVALUATION.md) describe the conditions for broader claims.

| Requirement | Evidence | Scope |
|---|---|---|
| FR-1.1 | [Request schema](../app/api/models.py) and [API experiment](../experiments/demo.py) | Text chat requests at `/v1/chat/completions` with `model=auto`. Streaming, tools and images are outside this subset. |
| FR-1.2 | [Request validation tests](../tests/test_cache_and_request_resilience.py) | Checks unsupported controls and size limits. Empty messages and streaming return 422 in the demo. |
| FR-2.1 | [Local embedding](../app/embeddings/embedder.py) | Embeds queries on the cache path. Forced routing can skip lookup. |
| FR-2.2 | [Lookup](../app/cache/cache_manager.py) and [policy tests](../tests/test_routing_and_verification_policy.py) | FAISS candidates enter three similarity zones. Guards can veto even high scores. |
| FR-2.3 | [Request handler](../app/api/routes.py) | Stores generated answers and metadata. Repeated requests exercise retrieval after insertion. |
| FR-2.4 | [Context tests](../tests/test_context_and_labels.py) | Context and generation settings separate answers. Tests check system prompt order, case and boundaries. |
| FR-2.5 | [Cache manager](../app/cache/cache_manager.py) and [expiry tests](../tests/test_cache_and_request_resilience.py) | Capacity eviction, expiry and stale-index repair. |
| FR-2.6 | [Policy tests](../tests/test_routing_and_verification_policy.py) | An eligible verification-band candidate needs a safe verdict. Conflicts are rejected earlier. |
| FR-2.9 | [Counters](../app/metrics/recorder.py) and [evaluation](../experiments/report.py) | Live operational counters and separate offline error labels. The service lacks authoritative live answer grades. |
| FR-2.10 | [Risk features](../app/risk/risk.py) | Fixed and adaptive floors compared on the same supplied candidates. |
| FR-2.11 | [Candidate metadata](../app/cache/models.py) and [exact reuse tests](../tests/test_exact_cache_reuse.py) | Source tier and creation information accompany cache entries. |
| FR-3.1 | [Query features](../app/router/features.py) and [feature comparison](../experiments/collect.py) | Four representations share the same five folds. |
| FR-3.2 | [Embedding router](../app/router/embedding_router.py) | Estimates the probability that large is needed according to the recorded judge rubric. This differs from absolute answer correctness. |
| FR-3.3 | [Routing policy](../app/decision/expected_cost.py) | Large at or above the configured large-needed probability threshold. |
| FR-3.4 | [Training entry point](../scripts/train_embedding_router.py) and [tests](../tests/test_embedding_router.py) | Label-based training and offline cross-validation. |
| FR-3.5 | [Router comparison](../experiments/report.py) | Fixed 120-character heuristic versus learned predictions offline. The heuristic is an experiment baseline only. |
| FR-3.9 | [Cache-aware policy](../app/decision/expected_cost.py) | Partial. The policy records expected costs and checks provenance. Safety rules govern verification. A calibrated minimum-expected-cost action selector remains outside the implementation. |
| FR-3.10 | [Fixed rule](../app/decision/fixed_rule.py) and [local comparison](../experiments/demo.py) | Compares both decision rules on identical requests without changing active settings. |
| FR-5.1 | [Adapters](../app/adapters/adapters.py) | Shared provider interface. New provider protocols still require adapter code. |
| FR-5.4 | [Adapter tests](../tests/test_adapters.py) | Usage and estimated-token handling. Historical comparison excludes estimated usage. |
| FR-6.1 | [Cost tests](../tests/test_cost.py) | Configured rates turn token counts into estimates. Invoices require separate reconciliation. |
| FR-6.2 | [Request handler](../app/api/routes.py) | Component timings include verification. Local client timing is collected separately. |
| FR-6.3 | [Metrics snapshot](../app/metrics/recorder.py) | JSON rates, tier counts and component percentiles. Complete live error rates and verified versus unverified end-to-end percentiles remain open. |
| FR-6.4 | [Request logging](../app/api/routes.py) and [database](../app/db/) | SQLite request records and traces. Raw logs stay local. |
| FR-6.5 | [Report](../experiments/report.py) | Cost comparisons accompany error or preference measures offline. Live savings counters alone cannot establish quality preservation. |
| FR-7.1 | [Reference checks](../experiments/demo.py) | Deterministic keys for short arithmetic, case and Python questions. No external generation benchmark score is claimed. |
| FR-7.2 | [Judge rubric](../app/router/labels.py) | Recorded pairwise judgments for open-ended router examples. |
| FR-7.3 | [Label generator](../scripts/generate_router_labels.py) and [bias tests](../tests/test_router_labels.py) | Two reversed orders at temperature zero with stored votes. Order-following votes excluded from agreement. |
| FR-7.5 | [Blinded grading](../eval/judge/grading.py) and [review tests](../tests/test_evaluation_tools.py) | Automatic reference checks on fixtures. Independent human grades for live outputs still needed. |
| FR-7.6 | [Judge metadata](../experiments/evidence/router.json) | Historical Gemini judge compared two GPT-OSS tiers. This establishes family separation only. |
| FR-8.1 | [Workload runner](../eval/baselines/runner.py) and [API exercise](../experiments/demo.py) | Ordered, timed requests. The exercise is sequential and excludes external provider response times. |
| FR-8.2 | [Generator](../eval/workloads/) and [tests](../tests/test_evaluation_tools.py) | Reproducible repeat and paraphrase mixes. |
| FR-8.3 | [Local results](../experiments/README.md#3-cache-effects-through-the-api) and [matched runner](../eval/README.md#matched-comparisons) | Seven required baselines and cold and warm RouteCache are implemented. [Live regression](EVALUATION.md#live-comparison) covers 180 requests with AI grades, client latency and estimated token costs. Independent grading and billing reconciliation remain open. |
| FR-8.4 | [Interactive curves](../experiments/report.html) | Model-selection and reuse trade-offs measured separately using projected costs. Upper similarity boundary fixed for nonidentical supplied candidates. |
| FR-8.5 | [Ablations](../experiments/README.md) | Verifier, risk, decision rule, embeddings and router features compared. Ranking comparisons do not establish live answer quality. |
| FR-8.6 | [Runner](../experiments/run.py) and [config](../experiments/config.json) | Rebuilds the tables and plots from stored observations without provider calls. |
| FR-8.7 | [Statistical summaries](../experiments/report.py) | Percentile intervals and paired comparisons. The zero-error fixture bootstrap cannot certify a safety target. |
| FR-8.9 | [PAWS](../experiments/README.md), [adversarial examples](../eval/stress_sets/adversarial_pairs.json) and [Hinglish generator](../eval/stress_sets/code_mixed.py) | Three separate stress slices. Independent linguistic annotation and external code-mixed validation remain open. |
| FR-9.1 | [Configuration](../config/config.yaml) and [validation tests](../tests/test_config.py) | Serving parameters remain separate from experimental sweeps. |
