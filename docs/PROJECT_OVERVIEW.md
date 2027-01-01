# RouteCache

RouteCache is a local proxy for text chat. It checks for a reusable answer
before routing a request to GPT-OSS-20B or GPT-OSS-120B. Small changes in a
question can change the answer even when the embedding is almost identical.
For example, “Is Q uppercase?” and “Is q uppercase?” need opposite answers.

## Request handling

| Capability | Current behavior |
|---|---|
| Text chat gateway | Accepts supported OpenAI-style text requests at `/v1/chat/completions` |
| Semantic retrieval | Uses normalized MiniLM vectors and FAISS to find nearby questions |
| Context-aware reuse | Checks ordered conversation history, temperature and serving-model generation settings |
| Reuse protection | Checks sensitive literal differences and verifies nonidentical eligible candidates |
| Routing | Chooses GPT-OSS-20B or GPT-OSS-120B with a saved embedding-based classifier |
| Persistence | Stores cache metadata and request records in SQLite |
| Freshness | Applies TTL and capacity eviction; generation changes invalidate matching |
| Observability | Reports cache decisions, router scores, verifier outcomes, timing and estimated cost |
| Recovery | Uses readiness checks, verifier worker recovery and bounded provider fallback |
| Experiment support | Includes pair generation, training, policy checking, frozen pilot preparation and replay support |

The deployed verifier is the trained DeBERTa cross-encoder. NLI is experimental.
The tuner can adjust cache thresholds for question matching under a development
canary and rollback checks. It monitors answer failures separately. The
supported deployment uses one server process. See the [study and limits](../release/research_evidence/semantic_auto_01/REPORT.md).
Streaming, images, tools, authentication and multi-tenant isolation are not
demonstrated capabilities.

## Pilot results

The trained verifier scored the Q/q pair above its 0.9999 threshold.
A deterministic case check now rejects that match before reuse.

| Result on the same 48 pairs | Before the change | After the change |
|---|---:|---:|
| Accepted | 7 | 6 |
| Correct reuse | 6 | 6 |
| Incorrect reuse | 1 | 0 |

Of the 24 equivalent pairs, 14 were blocked by deterministic checks and
four were rejected elsewhere in the pipeline. The remaining six give a
reuse rate of 25% for equivalent pairs.

This pilot informed the change. With only six accepted pairs, the descriptive
upper bound on the wrong-hit rate is 31.08%. The 2% target remains unverified.

## Live comparison

On [five groups across nine passes](../release/EVALUATION.md#live-comparison),
cold RouteCache reused 6/20 answers. Immediate replay reused 20/20.
Both passes scored 20/20 under AI grading. Similarity alone missed all five
meaning changes. Cold RouteCache saved an estimated 39.2% in token cost
against always large, while always small saved 43.1% with the same accuracy.
The sample is too small to establish production performance.

The [research report](RESEARCH_REPORT.md) includes the figures, methods and
limitations. The [evaluation criteria](../release/EVALUATION.md#acceptance-criteria)
list the remaining experiments.
