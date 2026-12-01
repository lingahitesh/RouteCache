"""Cost-aware cache/router policy with mandatory verification in the VERIFY band."""

from app.cache.models import CacheCandidate
from app.cost import compute_cost
from app.decision.base import Action, DecisionTrace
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
        self.C_small = compute_cost(500, 200, config.models["small"].price_in, config.models["small"].price_out)
        self.C_large = compute_cost(500, 200, config.models["large"].price_in, config.models["large"].price_out)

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
        values = {
            Action.VERIFY: self.C_verify + self.penalty_lambda * verify_risk,
            Action.SMALL: self.C_small + self.penalty_lambda * self._estimate_wrong_prob_route(Action.SMALL, p_large),
            Action.LARGE: self.C_large + self.penalty_lambda * self._estimate_wrong_prob_route(Action.LARGE, p_large),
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
        if zone == "SERVE" and candidate.provenance.source_model != "small":
            return DecisionTrace(
                action=Action.SERVE, zone="SERVE", similarity=candidate.similarity,
                risk_score=risk_score, risk_flags=risk_features.active_flags,
                thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
            )

        # A hard new query must not directly reuse a SMALL-tier answer. This
        # is the provenance rule that was previously unreachable.
        if zone == "SERVE":
            p_large = self.router.predict(router_features)
            if p_large < self.hard_query_threshold:
                return DecisionTrace(
                    action=Action.SERVE, zone="SERVE", similarity=candidate.similarity,
                    risk_score=risk_score, risk_flags=risk_features.active_flags,
                    thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
                    router_score=p_large,
                )
            provenance_override = True

        # VERIFY is intentionally mandatory: an answer can only be served
        # from this band after the verifier explicitly declares it safe.
        if p_large is None:
            p_large = self.router.predict(router_features)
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
