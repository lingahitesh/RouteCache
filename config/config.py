"""
RouteCache configuration loader.

Reads config.yaml, validates all fields via Pydantic, and returns a
typed Config object that every other module imports.

Traceability: FR-9.1 (all parameters from YAML config)
Build Plan: Step 1
"""

import os
import yaml
from functools import lru_cache
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from typing import Literal

load_dotenv()


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ─── Model Definitions ───────────────────────────────────────────────

class ModelConfig(StrictBaseModel):
    """One LLM provider entry (small, large, or judge)."""
    name: str                          # model name as the provider expects it
    price_in: float                    # USD per input token
    price_out: float                   # USD per output token
    base_url: str                      # OpenAI-compatible API base URL
    api_key_env: str | None = None     # env var name holding the API key
    max_tokens: int | None = None      # output cap per call; None = the adapter default (8192). A reply cut off by it is an error
    reasoning_effort: Literal["low", "medium", "high"] | None = None   # reasoning models only (e.g. gpt-oss): less thinking leaves room for the answer


# ─── Cache ────────────────────────────────────────────────────────────

class CacheConfig(StrictBaseModel):
    """Three-zone cache settings (SRS FR-2.2, FR-2.5)."""
    t_low: float                       # lower similarity threshold
    t_high: float                      # upper similarity threshold
    ttl_seconds: int                   # default TTL for cache entries
    ttl_seconds_temporal: int          # shorter TTL for time-sensitive entries
    eviction: Literal["lru", "lfu"]    # eviction policy
    max_entries: int                   # max cache size (NFR-1)
    top_k: int = 5                     # FAISS search returns this many candidates

    @field_validator("t_high")
    @classmethod
    def t_high_above_t_low(cls, v, info):
        if "t_low" in info.data and v <= info.data["t_low"]:
            raise ValueError(f"t_high ({v}) must be > t_low ({info.data['t_low']})")
        return v


# ─── Risk ─────────────────────────────────────────────────────────────

class RiskConfig(StrictBaseModel):
    """Risk-adaptive threshold settings (SRS FR-2.10, C2)."""
    policy: Literal["fixed", "adaptive"]
    adaptive_slope: float = 0.05       # how much risk_score shifts thresholds
    features: list[str]                # active risk detectors


# ─── Verifier ─────────────────────────────────────────────────────────

class VerifierConfig(StrictBaseModel):
    """Verification settings for borderline cache hits (SRS FR-2.6, C1)."""
    type: Literal["cross_encoder", "nli"]
    model_name: str                    # HuggingFace model identifier
    pass_threshold: float              # score above = SAFE
    timeout_ms: int = 5000             # max ms before timeout error


# ─── Router ───────────────────────────────────────────────────────────

class RouterConfig(StrictBaseModel):
    """Model routing settings (SRS FR-3.1–FR-3.5)."""
    model: Literal["logistic_regression", "lightgbm"]
    threshold: float                   # P(large) decision boundary
    model_path: str = "data/router_model.pkl"  # relative to project root


# ─── Decision Engine ─────────────────────────────────────────────────

class DecisionConfig(StrictBaseModel):
    """Joint cache-router decision settings (SRS FR-3.9, C3)."""
    policy: Literal["expected_cost", "fixed_rule"] = "expected_cost"
    penalty_lambda: float              # weight on wrong-hit risk
    wrong_hit_ceiling: float           # NFR-3 target
    hard_query_threshold: float = 0.70 # provenance override trigger
    verifier_cost_usd: float = 0.0     # measured/injected verifier compute cost estimate


# ─── Logging ──────────────────────────────────────────────────────────

class LoggingConfig(StrictBaseModel):
    """Logging and database settings (SRS FR-6.4, NFR-9)."""
    level: str = "INFO"
    db_path: str = "data/routecache.db"  # relative to project root
    json_log_path: str = "logs/requests.jsonl"  # relative to project root


# ─── Embedding ────────────────────────────────────────────────────────

class EmbeddingConfig(StrictBaseModel):
    """Local embedding model settings (SRS FR-2.1)."""
    model_name: str = "all-MiniLM-L6-v2"
    dimension: int = 384
    normalize: bool = True


# ─── Tuning ────────────────────────────────────────────────────────

class TuningConfig(StrictBaseModel):
    """Self-optimizing cache thresholds (see app/tuning)."""
    mode: Literal["off", "shadow", "auto"] = "off"
    audit_rate: float = 0.10
    explore_rate: float = 0.05
    explore_margin: float = 0.05
    retune_every: int = 50
    window: int = 3000
    use_canary: bool = True
    canary_path: str | None = None     # development-only labelled pairs; never eval/test data
    min_n_eff: float = 30.0
    min_pass_rate: float = 0.25
    alpha: float = 0.30
    max_tighten: float = 0.03
    max_loosen: float = 0.005
    t_high_bounds: tuple[float, float] = (0.85, 0.99)
    t_low_bounds: tuple[float, float] = (0.70, 0.95)


# ─── Top-Level Config ────────────────────────────────────────────────

class Config(StrictBaseModel):
    """
    Top-level configuration object. Loaded once at process start.
    Every module receives this (or a slice of it) via dependency injection.
    """
    models: dict[str, ModelConfig]
    cache: CacheConfig
    risk: RiskConfig
    verifier: VerifierConfig
    router: RouterConfig
    decision: DecisionConfig
    logging: LoggingConfig = LoggingConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    tuning: TuningConfig = TuningConfig()

    @model_validator(mode="after")
    def validate_operational_ranges(self):
        if not {"small", "large"}.issubset(self.models):
            raise ValueError("models must define small and large entries")
        if any(model.price_in < 0 or model.price_out < 0 for model in self.models.values()):
            raise ValueError("model prices must be non-negative")
        if not 0 <= self.cache.t_low < self.cache.t_high <= 1:
            raise ValueError("cache thresholds must satisfy 0 <= t_low < t_high <= 1")
        if min(self.cache.ttl_seconds, self.cache.ttl_seconds_temporal, self.cache.max_entries, self.cache.top_k, self.verifier.timeout_ms, self.embedding.dimension, self.tuning.retune_every, self.tuning.window) <= 0:
            raise ValueError("TTLs, cache capacity, top-k, timeout, dimension and tuning counts must be positive")
        probabilities = (self.risk.adaptive_slope, self.verifier.pass_threshold, self.router.threshold, self.decision.wrong_hit_ceiling, self.decision.hard_query_threshold, self.tuning.audit_rate, self.tuning.explore_rate, self.tuning.min_pass_rate, self.tuning.alpha)
        if any(not 0 <= value <= 1 for value in probabilities):
            raise ValueError("configured probabilities and rates must be in [0, 1]")
        if self.decision.penalty_lambda < 0 or self.decision.verifier_cost_usd < 0:
            raise ValueError("decision cost parameters must be non-negative")
        valid_features = {"numbers", "negation", "entities", "code", "math", "temporal", "comparison"}
        if not set(self.risk.features).issubset(valid_features):
            raise ValueError("risk.features contains an unsupported detector")
        if not self.embedding.normalize:
            raise ValueError("embedding.normalize must be true for cosine similarity with IndexFlatIP")
        return self


@lru_cache(maxsize=1)
def load_config(path: str = "config.yaml") -> Config:
    """
    Load and validate the YAML config file.
    
    Fix 2.5: Cached with lru_cache to avoid reparsing YAML on every call.

    Args:
        path: Filename relative to the config/ directory.
              Default: "config.yaml"

    Returns:
        A fully validated Config object.

    Raises:
        FileNotFoundError: if the YAML file doesn't exist.
        pydantic.ValidationError: if any field is missing or has the wrong type.
            This is intentional — fail loudly on bad config, never silently
            use defaults for required fields.
    """
    full_path = os.path.join(os.path.dirname(__file__), path)
    with open(full_path, "r") as f:
        raw = yaml.safe_load(f)
    return Config(**raw)