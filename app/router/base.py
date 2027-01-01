"""
Router protocol — the prediction contract for all router implementations.
"""

from typing import Protocol
from app.router.features import RouterFeatures


class Router(Protocol):
    """
Common prediction interface for the feature-based and embedding-based routers.
    """
    def predict(self, features: RouterFeatures) -> float:
        """
        Predict the probability that the large model is needed.

        Args:
            features: Extracted query features.

        Returns:
            P(large_needed) in [0, 1]. If >= config.router.threshold,
            route to the large model; otherwise route to small.
        """
        ...
