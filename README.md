# RouteCache

**An intelligent semantic caching and model-routing engine for Large Language Model (LLM) applications.**

RouteCache is middleware designed to sit between applications and LLM providers. It aims to reduce inference latency and API costs while maintaining response quality through semantic caching, risk-aware cache decisions, and intelligent model routing.

Instead of forwarding every request directly to an LLM, RouteCache evaluates whether a previous response can be safely reused, whether a candidate requires verification, or whether the request should be sent to an appropriate language model.

---

## Table of Contents

- [Overview](#overview)
- [The Problem](#the-problem)
- [Core Architecture](#core-architecture)
- [Request Lifecycle](#request-lifecycle)
- [Three-Zone Semantic Cache](#three-zone-semantic-cache)
- [Risk-Aware Thresholds](#risk-aware-thresholds)
- [Intelligent Model Routing](#intelligent-model-routing)
- [Technology Stack](#technology-stack)
- [API Usage](#api-usage)
- [Installation](#installation)
- [Configuration](#configuration)
- [Evaluation and Benchmarking](#evaluation-and-benchmarking)
- [Project Structure](#project-structure)
- [Development Roadmap](#development-roadmap)
- [Design Principles](#design-principles)

---

## Overview

Traditional LLM applications frequently send repeated or semantically similar requests to language models. Even when a previous request has already produced a usable response, another inference call may still be made.

Traditional exact-match caching helps only when requests are identical. It cannot recognize that differently worded queries may express the same intent.

RouteCache explores a more intelligent approach.

It combines:

1. **Semantic caching:** Identifies potentially reusable responses using vector similarity.
2. **Risk-aware cache decisions:** Adjusts cache acceptance criteria according to the characteristics of a query.
3. **Response verification:** Evaluates borderline cache matches before reusing their responses.
4. **Model routing:** Selects an appropriate model based on request complexity and expected cost.
5. **Performance monitoring:** Tracks latency, token consumption, model usage, cache decisions, and estimated inference costs.

The objective is not simply to maximize cache hits. It is to maximize useful cache reuse while controlling incorrect response reuse.

## The Problem

Consider two requests:

```text
Request A: What is the capital of France?

Request B: Which city serves as the capital of France?
```

An exact-match cache treats these as different requests.

A semantic cache can recognize their similarity and potentially reuse an existing response.

However, semantic similarity does not necessarily imply equivalent meaning.

Consider:

```text
Request A: What is the price of product 123?

Request B: What is the price of product 124?
```

These requests are structurally similar but may require completely different answers.

This creates the central challenge of semantic caching:

**How can a system identify reusable responses without incorrectly treating similar but meaningfully different requests as equivalent?**

RouteCache approaches this problem through multiple decision stages rather than relying on a single similarity threshold.

## Core Architecture

RouteCache is designed around independently configurable components.

| Component | Responsibility |
|---|---|
| API Layer | Receives and validates application requests |
| Embedding Engine | Converts queries into vector representations |
| Semantic Cache | Retrieves potentially relevant previous requests |
| Risk Analyzer | Identifies potentially sensitive query characteristics |
| Threshold Policy | Resolves cache similarity thresholds |
| Verifier | Evaluates borderline cache candidates |
| Decision Engine | Determines whether to reuse, verify, or bypass a candidate |
| Model Router | Selects an appropriate model |
| Provider Adapters | Communicate with external or local LLM providers |
| Metrics Engine | Records performance, latency, and cost information |

### High-Level Architecture

```mermaid
flowchart TD
    A[Client Application] --> B[FastAPI Gateway]
    B --> C[Request Normalization]
    C --> D[Embedding Engine]
    C --> E[Risk Analyzer]

    D --> F[Semantic Cache Search]
    E --> G[Threshold Policy]
    G --> F

    F --> H{Cache Decision}

    H -->|High Confidence| I[Reuse Cached Response]
    H -->|Borderline Match| J[Response Verification]
    H -->|Cache Miss| K[Model Router]

    J -->|Verified| I
    J -->|Rejected| K

    K --> L[Provider Adapter]
    L --> M[Selected LLM]

    M --> N[Response Processing]
    N --> O[Cache Storage]

    I --> P[Response + Metadata]
    O --> P
```

## Request Lifecycle

A typical request follows this sequence:

1. **Request reception:** The API receives an incoming request.
2. **Normalization:** The request is parsed and its relevant context and parameters are prepared.
3. **Embedding generation:** The query is converted into a vector representation.
4. **Risk analysis:** Query characteristics such as numbers, negation, named entities, code, mathematics, and temporal references are examined.
5. **Threshold resolution:** The system determines the applicable similarity thresholds.
6. **Semantic retrieval:** The vector index retrieves the nearest cached candidates.
7. **Cache decision:** The candidate is classified into the appropriate cache zone.
8. **Verification:** Borderline candidates may undergo a second-stage verification process.
9. **Model routing:** Requests that cannot safely use cached responses are forwarded to an appropriate model.
10. **Response storage:** Eligible responses are stored with their provenance and associated metadata.
11. **Metrics collection:** Latency, token usage, cost, and decision information are recorded.

## Three-Zone Semantic Cache

RouteCache uses two similarity thresholds to divide semantic matches into three decision zones.

Let:

- \(S\) = similarity between the incoming query and retrieved candidate.
- \(T_{low}\) = lower similarity threshold.
- \(T_{high}\) = upper similarity threshold.

The basic policy is:

| Condition | Zone | Action |
|---|---|---|
| \(S < T_{low}\) | MISS | Do not reuse the candidate |
| \(T_{low} \leq S < T_{high}\) | VERIFY | Perform additional verification |
| \(S \geq T_{high}\) | SERVE | Eligible for direct cache reuse under the configured policy |

Illustrative thresholds:

```yaml
cache:
  t_low: 0.82
  t_high: 0.93
```

These values are examples, not universal optimal thresholds. They must be calibrated using evaluation data.

Importantly, a high embedding similarity score is not itself proof that two queries require the same answer.

## Risk-Aware Thresholds

A central research direction in RouteCache is risk-adaptive cache acceptance.

Some queries contain characteristics that make incorrect cache reuse particularly dangerous.

Examples include:

- Numbers and numerical identifiers
- Negation and logical conditions
- Named entities
- Code and programming expressions
- Mathematical expressions
- Temporal references

The risk analyzer identifies these characteristics and supplies them to the threshold policy.

The intended behavior is to apply stricter cache acceptance criteria when a query has higher semantic risk.

RouteCache also supports investigating fixed-threshold and adaptive-threshold policies to measure whether risk adaptation actually improves cache correctness.

## Response Verification

Borderline semantic matches can be passed through a verification stage.

The architecture investigates two verification approaches:

**1. Cross-Encoder Verification**

A cross-encoder evaluates a pair of queries jointly rather than independently comparing their embeddings.

**2. Natural Language Inference (NLI)**

An NLI-based verifier evaluates entailment relationships between query representations.

The purpose is to determine whether a retrieved candidate is sufficiently equivalent to the incoming request to justify response reuse.

Verification should be evaluated independently. A verifier should not be assumed to improve correctness without experimental evidence.

## Intelligent Model Routing

When a request cannot safely use a cached response, RouteCache can route it to an appropriate language model.

The intended routing strategy considers request complexity, model capability, expected latency, and inference cost.

The architecture supports two conceptual model tiers:

- **Small model:** Lower-cost inference for requests that do not require stronger model capabilities.
- **Large model:** More capable inference for complex or demanding requests.

The router is designed to optimize the trade-off between response quality and inference cost.

A future extension is a cascading strategy in which a small model handles the initial request and uncertain responses are escalated to a larger model.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| FastAPI | API gateway |
| Pydantic | Request and response validation |
| Sentence Transformers | Text embeddings |
| MiniLM | Lightweight embedding model |
| FAISS | Vector similarity search |
| SQLite | Persistent metadata and records |
| HTTPX | Asynchronous HTTP communication |
| Groq API | Hosted LLM inference |
| Gemini API | Hosted LLM inference |
| PyYAML | Configuration management |
| Pytest | Testing |

Additional technologies under consideration include cross-encoders, NLI models, scikit-learn, LightGBM, Redis, and Prometheus.

## API Usage

RouteCache exposes an OpenAI-style chat completion interface.

### Endpoint

```http
POST /v1/chat/completions
```

### Example Request

```json
{
  "model": "auto",
  "messages": [
    {
      "role": "user",
      "content": "What is semantic caching?"
    }
  ],
  "temperature": 0
}
```

### Example Response

```json
{
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "Semantic caching stores and reuses responses for semantically similar requests."
      }
    }
  ],
  "x_routecache": {
    "cache": "miss",
    "zone": "miss",
    "similarity": null,
    "decision": "model_inference",
    "route": "large"
  }
}
```

The response metadata above illustrates the intended interface. Actual metadata fields depend on the implemented API version.

### Health Check

```http
GET /health
```

Used to verify whether the API service is running.

## Installation

### Prerequisites

- Python 3.10 or later
- Git
- pip
- API credentials for the providers being used

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd RouteCache
```

### 2. Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

Use only the credentials required by your configured providers. The exact environment variable names must match the application configuration.

Never commit API keys or other secrets to version control.

### 5. Start the API Server

Run the FastAPI application using its actual application module:

```bash
uvicorn <application_module>:app --reload
```

For example, if the application instance is defined in `app.main`:

```bash
uvicorn app.main:app --reload
```

The API documentation is then available at:

```text
http://127.0.0.1:8000/docs
```

## Configuration

RouteCache is intended to use configuration-driven parameters so that experiments can be reproduced without modifying application code.

An illustrative configuration:

```yaml
embedding:
  model: sentence-transformers/all-MiniLM-L6-v2
  normalize_embeddings: true

cache:
  enabled: true
  t_low: 0.82
  t_high: 0.93
  top_k: 5

routing:
  enabled: true
  default_model: large

verification:
  enabled: true

metrics:
  enabled: true
```

This is an example configuration schema. Only parameters supported by the current implementation should be enabled.

## Evaluation and Benchmarking

RouteCache is not intended to be evaluated solely by its cache-hit rate.

A system that produces many incorrect cache hits is not a successful caching system.

The evaluation strategy therefore considers multiple dimensions.

| Metric | Purpose |
|---|---|
| Cache Hit Rate | Measures the proportion of requests served from cache |
| Wrong-Hit Rate | Measures incorrect cache reuse |
| Cache Precision | Measures the correctness of accepted cache matches |
| Latency | Measures response time |
| P50 / P95 / P99 | Measures latency distribution |
| Token Consumption | Measures input and output token usage |
| Estimated API Cost | Measures inference expenditure |
| Quality Retention | Measures response quality relative to a baseline |
| Throughput | Measures requests handled over time |

Experiments should compare:

1. Direct LLM inference without caching.
2. Exact-match caching.
3. Fixed-threshold semantic caching.
4. Semantic caching with verification.
5. Risk-adaptive semantic caching.
6. Cache-aware model routing.

The evaluation process should also include adversarial near-duplicate queries, such as number substitutions, negation changes, and named-entity substitutions.

Where possible, experiments should use recorded model outputs so that evaluations can be repeated without making unnecessary paid API calls.

## Project Structure

The following is the intended logical organization. Directory names should be aligned with the actual repository implementation.

```text
RouteCache/
│
├── app/
│   ├── api/
│   ├── cache/
│   ├── embeddings/
│   ├── risk/
│   ├── verifier/
│   ├── router/
│   ├── decision/
│   ├── adapters/
│   ├── metrics/
│   └── config/
│
├── data/
│   ├── recorded_outputs/
│   ├── processed/
│   └── stress_sets/
│
├── experiments/
│   ├── baselines/
│   ├── workloads/
│   ├── benchmarks/
│   └── results/
│
├── tests/
│
├── notebooks/
│
├── configs/
│
├── scripts/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Development Roadmap

RouteCache is being developed incrementally.

The major development areas are:

- [ ] Core API and provider abstraction
- [ ] Embedding generation and vector retrieval
- [ ] Persistent semantic cache
- [ ] Three-zone cache decision policy
- [ ] Risk-feature extraction
- [ ] Adaptive threshold resolution
- [ ] Cross-encoder and NLI verification
- [ ] Intelligent model routing
- [ ] Response provenance and metadata
- [ ] Cost and latency monitoring
- [ ] Reproducible evaluation framework
- [ ] Adversarial and code-mixed stress testing
- [ ] Concurrency and failure-handling tests
- [ ] Docker deployment and CI/CD

The checklist should be updated as components are implemented and tested.

## Design Principles

RouteCache follows several engineering principles:

**Correctness over cache-hit rate**

A cache hit is useful only when the reused response is appropriate for the incoming request.

**Modular architecture**

Caching, verification, routing, provider communication, and metrics should remain independently testable and configurable.

**Graceful degradation**

Failures in optional cache or verification components should not unnecessarily prevent requests from reaching a configured fallback model.

**Reproducible experimentation**

Configuration, seeds, recorded outputs, and evaluation datasets should make experiments repeatable.

**Measured optimization**

Performance improvements should be supported by latency, cost, throughput, and response-quality measurements.

**Transparent decisions**

Cache decisions should expose useful metadata, including similarity, thresholds, verification results, routing decisions, and response provenance.

---

## Project Status

RouteCache is an actively developing engineering and experimentation project. Its architecture includes semantic caching, risk-aware decision-making, response verification, and model routing.

Not every architectural component should be considered production-ready. Implementation status and benchmark results should be documented as they become available.

---

**RouteCache — Making LLM inference more efficient through intelligent caching and routing.**