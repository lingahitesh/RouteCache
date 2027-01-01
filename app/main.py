from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api import routes as routes_module
from app.api.routes import initialize_runtime, router
from app.api.analytics import router as analytics_router
from app.api.home import router as home_router
from app.verifier.recovery import VerifierRecovery

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize optional components without making ASGI startup fatal."""
    initialize_runtime()
    verifier = getattr(routes_module.decision_policy, "verifier", None)
    recovery = VerifierRecovery(verifier) if verifier is not None else None
    if recovery is not None:
        recovery.start()
    print("RouteCache startup complete")
    try:
        yield
    finally:
        if recovery is not None:
            recovery.stop()
        if verifier is not None and hasattr(verifier, "close"):
            verifier.close()
        print("RouteCache shutdown")

app = FastAPI(
    title="RouteCache",
    description="Verified semantic caching and risk-adaptive routing",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
app.include_router(analytics_router)
app.include_router(home_router)
