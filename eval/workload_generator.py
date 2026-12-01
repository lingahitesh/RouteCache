"""Reproducible workloads with genuine repeats and non-identity paraphrases."""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class WorkloadConfig:
    n_unique_queries: int = 100
    total_requests: int = 500
    exact_repeat_rate: float = 0.3
    paraphrase_rate: float = 0.2
    zipf_exponent: float = 1.2
    seed: int = 42


PARAPHRASE_TEMPLATES = [
    ("ask", lambda query: f"Can you tell me: {query.lower().rstrip('?')}?"),
    ("explain", lambda query: f"{query.rstrip('?')}. Please explain."),
    ("want_to_know", lambda query: f"I want to know: {query.lower()}"),
    ("contraction", lambda query: query.replace("What is", "What's").replace("How do I", "How can I")),
    ("quick_question", lambda query: f"Quick question: {query.lower()}"),
]


def _paraphrase(query: str, rng: random.Random) -> tuple[str, str] | None:
    """Return a non-identical candidate or None when no template changes it."""
    templates = list(PARAPHRASE_TEMPLATES)
    rng.shuffle(templates)
    for template_id, transform in templates:
        candidate = transform(query)
        if candidate != query:
            return candidate, template_id
    return None


def generate_workload(base_queries: list[str], config: WorkloadConfig | None = None) -> list[dict]:
    """Generate a workload where every repeat/paraphrase follows its original."""
    config = config or WorkloadConfig()
    if config.total_requests < 1:
        return []
    queries = base_queries[: config.n_unique_queries]
    if not queries:
        raise ValueError("base_queries must contain at least one query")
    if not 0 <= config.exact_repeat_rate <= 1 or not 0 <= config.paraphrase_rate <= 1:
        raise ValueError("repeat and paraphrase rates must be between 0 and 1")
    if config.exact_repeat_rate + config.paraphrase_rate > 1:
        raise ValueError("repeat and paraphrase rates cannot sum above 1")

    rng = random.Random(config.seed)
    weights = [1 / (index + 1) ** config.zipf_exponent for index in range(len(queries))]
    total = sum(weights)
    weights = [weight / total for weight in weights]
    seen: dict[int, int] = {}
    workload: list[dict] = []

    # Seed originals so derived requests always have a preceding parent.
    for index in range(min(len(queries), config.total_requests)):
        workload.append({"query": queries[index], "type": "original", "source_idx": index, "parent_request_id": None})
        seen[index] = len(workload) - 1

    while len(workload) < config.total_requests:
        index = rng.choices(range(len(queries)), weights=weights, k=1)[0]
        roll = rng.random()
        parent = seen.get(index)
        if parent is not None and roll < config.exact_repeat_rate:
            item = {"query": queries[index], "type": "repeat", "source_idx": index, "parent_request_id": parent}
        elif parent is not None and roll < config.exact_repeat_rate + config.paraphrase_rate:
            transformed = _paraphrase(queries[index], rng)
            if transformed is None:
                item = {"query": queries[index], "type": "repeat", "source_idx": index, "parent_request_id": parent}
            else:
                text, template_id = transformed
                item = {"query": text, "type": "paraphrase", "source_idx": index, "parent_request_id": parent, "transformation": template_id}
        else:
            item = {"query": queries[index], "type": "original", "source_idx": index, "parent_request_id": None}
            seen[index] = len(workload)
        workload.append(item)
    return workload


def save_workload(workload: list[dict], path: str = "eval/workloads/default.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(workload, indent=2), encoding="utf-8")


def load_workload(path: str = "eval/workloads/default.json") -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
