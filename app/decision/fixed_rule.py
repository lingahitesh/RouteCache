"""
Rule-based cache policy with mandatory verification for nonidentical candidates.

Eligible exact repeats can serve directly. Other candidates in an eligible
similarity zone require SAFE; misses and rejected candidates use the router.
"""

from config.config import load_config
from app.decision.base import Action, DecisionTrace
from app.cache.models import CacheCandidate
from app.risk.risk import RiskFeatures
from app.router.features import RouterFeatures
from app.verifier import create_verifier


class FixedRulePolicy:
    """
    Fixed-rule decision policy (FR-3.10 baseline).

    No expected-cost comparison. No provenance override.
    SERVE zone = exact-match serve or verify. VERIFY zone = verify. MISS = route.
    """

    def __init__(self):
        config = load_config()
        self.router_threshold = config.router.threshold
        self.verifier = create_verifier()
        from app.router import create_router
        self.router = create_router()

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

        # MISS: route to model
        if zone == "MISS" or candidate is None:
            p_large = self.router.predict(router_features)
            action = Action.LARGE if p_large >= self.router_threshold else Action.SMALL

            return DecisionTrace(
                action=action,
                zone="MISS",
                similarity=None,
                risk_score=risk_score,
                risk_flags=risk_features.active_flags,
                router_score=p_large,
            )

        # Similarity alone cannot justify skipping verification.
        if zone == "SERVE" and router_features.raw_query == candidate.query:
            return DecisionTrace(
                action=Action.SERVE,
                zone="SERVE",
                similarity=candidate.similarity,
                risk_score=risk_score,
                risk_flags=risk_features.active_flags,
                thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
            )

        # Verify both the VERIFY band and nonidentical SERVE-band candidates.
        verifier_result = self.verifier.check(
            new_query=router_features.raw_query,
            cached_query=candidate.query,
        )

        if verifier_result.verdict == "SAFE":
            action = Action.SERVE
        else:
            # Verification failed — route to model
            p_large = self.router.predict(router_features)
            action = Action.LARGE if p_large >= self.router_threshold else Action.SMALL

        return DecisionTrace(
            action=action,
            zone=zone,
            similarity=candidate.similarity,
            risk_score=risk_score,
            risk_flags=risk_features.active_flags,
            thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
            verifier_result=verifier_result,
            router_score=p_large if verifier_result.verdict != "SAFE" else None,
        )
