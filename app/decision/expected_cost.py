"""Cost-aware cache/router policy with mandatory verification in the VERIFY band."""

from app.cache.models import CacheCandidate
from app.cost import compute_cost
from app.decision.base import Action, DecisionTrace
from app.decision.token_estimator import TokenEstimator
from app.errors import RouterUnavailableError
from app.risk.risk import RiskFeatures
from app.router import create_router
from app.router.features import RouterFeatures
from app.verifier import create_verifier
from config.config import load_config


class ExpectedCostPolicy:
    """Joint policy that preserves the three-zone cache safety contract."""

    def __init__(self):
        config = load_config()
        self.config = config
        self.penalty_lambda = config.decision.penalty_lambda
        self.hard_query_threshold = config.decision.hard_query_threshold
        self.router_threshold = config.router.threshold
        self.verifier = create_verifier()
        self.router = create_router()
        self.C_verify = config.decision.verifier_cost_usd
        # Expected tokens come from real calls (observe_usage) and from the usage stored with cache entries
        # (warm_start_tokens), not from a fixed 500/200 guess. Until data exists the estimator reports source "default".
        self.tokens = TokenEstimator()

        # Start-up snapshots kept for compatibility; the live, learned values come from model_cost().
        self.C_small = self.model_cost("small")
        self.C_large = self.model_cost("large")

    def model_cost(self, model_key: str, entry_tokens_out: int | None = None) -> float:
        """Expected USD for one call to model_key, from learned token counts."""
        tokens, config = getattr(self, "tokens", None), getattr(self, "config", None)
        if tokens is None or config is None:       # hand-built instances (tests) set C_small / C_large directly
            return self.C_small if model_key == "small" else self.C_large
        est = tokens.estimate(model_key, entry_tokens_out)
        model = config.models[model_key]
        return compute_cost(est.tokens_in, est.tokens_out, model.price_in, model.price_out)

    def observe_usage(self, model_key: str, tokens_in, tokens_out) -> None:
        """Called by the API after every successful model call."""
        if getattr(self, "tokens", None) is not None:
            self.tokens.observe(model_key, tokens_in, tokens_out)

    def warm_start_tokens(self, summary: dict) -> None:
        """summary: {model_key: (n, mean_in, mean_out)} read from the cache at start-up."""
        if getattr(self, "tokens", None) is not None:
            self.tokens.warm_start(summary)

    def _route_action(self, p_large: float) -> Action:
        return Action.LARGE if p_large >= self.router_threshold else Action.SMALL

    def _estimate_wrong_prob_verify(
        self,
        similarity: float,
        t_low: float,
        t_high: float,
        risk_score: float,
        provenance_tier: str,
    ) -> float:
        """Conservative, documented placeholder until calibrated development data exists."""
        span = max(t_high - t_low, 1e-6)
        closeness = min(max((t_high - similarity) / span, 0.0), 1.0)
        probability = 0.001 + 0.02 * closeness + 0.001 * risk_score
        if provenance_tier == "small":
            probability += 0.005
        return min(probability, 1.0)

    def _estimate_wrong_prob_route(self, action: Action, p_large: float) -> float:
        return p_large * 0.1 if action == Action.SMALL else 0.005

    def _expected_costs(
        self,
        candidate: CacheCandidate,
        p_large: float,
        risk_score: float,
        t_low: float,
        t_high: float,
    ) -> dict[str, float]:
        """Expose the current cost model for observability, not zone bypassing."""
        verify_risk = self._estimate_wrong_prob_verify(
            candidate.similarity, t_low, t_high, risk_score, candidate.provenance.source_model
        )
        entry_out = candidate.generation_tokens_out       # a similar answer's real length predicts this answer's length
        values = {
            Action.VERIFY: self.C_verify + self.penalty_lambda * verify_risk,
            Action.SMALL: self.model_cost("small", entry_out) + self.penalty_lambda * self._estimate_wrong_prob_route(Action.SMALL, p_large),
            Action.LARGE: self.model_cost("large", entry_out) + self.penalty_lambda * self._estimate_wrong_prob_route(Action.LARGE, p_large),
        }
        return {action.value: round(value, 8) for action, value in values.items()}

    def _verify_or_route(
        self,
        candidate: CacheCandidate,
        router_features: RouterFeatures,
        p_large: float,
    ) -> tuple[Action, object]:
        result = self.verifier.check(
            new_query=router_features.raw_query,
            cached_query=candidate.query,
        )
        return (Action.SERVE if result.verdict == "SAFE" else self._route_action(p_large)), result

    def _decide_without_router(self, candidate, risk_features, router_features, zone, risk_score, t_low, t_high) -> DecisionTrace:
        """
        The router is down, so neither the hard-query rule nor the small/large choice can be made. The cache decision must not
        depend on it: the verifier still runs, so a good candidate is served (an identical question skips the verifier), and
        a rejected one goes to the large model with the verdict recorded. Without this, a dead router also silenced the verifier.
        """
        thresholds = {"t_low": t_low, "t_high": t_high}
        # Case can matter even in prose ("Is A uppercase?"). Only an exact,
        # case- and whitespace-preserving match can skip verification.
        same = router_features.raw_query == candidate.query
        result = None if same else self.verifier.check(new_query=router_features.raw_query, cached_query=candidate.query)
        serve = same or result.verdict == "SAFE"
        return DecisionTrace(
            action=Action.SERVE if serve else Action.LARGE, zone=zone, similarity=candidate.similarity,
            risk_score=risk_score, risk_flags=risk_features.active_flags, thresholds=thresholds,
            router_score=None, verifier_result=result,
        )

    def decide(
        self,
        candidate: CacheCandidate | None,
        risk_features: RiskFeatures,
        router_features: RouterFeatures,
        zone: str,
        risk_score: float,
        effective_t_low: float,
        effective_t_high: float,
    ) -> DecisionTrace:
        if zone == "MISS" or candidate is None:
            p_large = self.router.predict(router_features)
            return DecisionTrace(
                action=self._route_action(p_large), zone="MISS", similarity=None,
                risk_score=risk_score, risk_flags=risk_features.active_flags,
                router_score=p_large,
            )

        provenance_override = False
        p_large = None
        exact_match = router_features.raw_query == candidate.query
        if zone == "SERVE" and exact_match and candidate.provenance.source_model != "small":
            return DecisionTrace(
                action=Action.SERVE, zone="SERVE", similarity=candidate.similarity,
                risk_score=risk_score, risk_flags=risk_features.active_flags,
                thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
            )

        # Similarity (even 1.0) cannot establish text identity: an uncased
        # embedder can map distinct questions to the same vector. Nonidentical
        # candidates require verification in every similarity zone.
        # Keep the existing SMALL-tier hard-query provenance rule as well.
        if zone == "SERVE":
            try:
                p_large = self.router.predict(router_features)
            except RouterUnavailableError:
                return self._decide_without_router(candidate, risk_features, router_features, zone, risk_score,
                                                   effective_t_low, effective_t_high)
            if exact_match and p_large < self.hard_query_threshold:
                return DecisionTrace(
                    action=Action.SERVE, zone="SERVE", similarity=candidate.similarity,
                    risk_score=risk_score, risk_flags=risk_features.active_flags,
                    thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
                    router_score=p_large,
                )
            provenance_override = candidate.provenance.source_model == "small" and p_large >= self.hard_query_threshold

        # VERIFY-band and nonidentical SERVE-band candidates require an
        # explicit SAFE verdict. The trace retains the similarity-based zone.
        if p_large is None:
            try:
                p_large = self.router.predict(router_features)
            except RouterUnavailableError:
                return self._decide_without_router(candidate, risk_features, router_features, zone, risk_score,
                                                   effective_t_low, effective_t_high)
        action, verifier_result = self._verify_or_route(candidate, router_features, p_large)
        return DecisionTrace(
            action=action, zone=zone, similarity=candidate.similarity,
            risk_score=risk_score, risk_flags=risk_features.active_flags,
            thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
            router_score=p_large, verifier_result=verifier_result,
            expected_costs=self._expected_costs(
                candidate, p_large, risk_score, effective_t_low, effective_t_high
            ),
            provenance_override=provenance_override,
        )
