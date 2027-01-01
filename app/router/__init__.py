"""
Router factory — returns the configured router implementation.

Usage:
    from app.router import create_router
    router = create_router()
    p_large = router.predict(features)
"""

import logging

from app.errors import RouterUnavailableError
from config.config import load_config
from app.router.base import Router
from app.router.logistic import LogisticRouter


def create_router() -> Router:
    config = load_config()
    if config.router.model == "logistic_regression":
        r = LogisticRouter()
        try:
            r.load()
        except FileNotFoundError:
            pass  # Not trained yet — will fail on predict() with a clear error
        return r
    elif config.router.model == "embedding_logistic":
        from app.router.embedding_router import EmbeddingRouter
        r = EmbeddingRouter()
        try:
            r.load()
        except (FileNotFoundError, RouterUnavailableError) as exc:
            # Not trained yet, or the file is an old LogisticRouter one: /health reports it and misses go to the large model.
            logging.getLogger(__name__).warning("Embedding router not loaded: %s", exc)
        return r
    elif config.router.model == "lightgbm":
        from app.router.lightgbm import LightGBMRouter
        r = LightGBMRouter()
        try:
            r.load()
        except (FileNotFoundError, RouterUnavailableError) as exc:
            logging.getLogger(__name__).warning("LightGBM router not loaded: %s", exc)
        return r
    else:
        raise ValueError(f"Unknown router model: {config.router.model}")
