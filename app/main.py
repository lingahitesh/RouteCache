from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api import routes as routes_module
from app.api.routes import initialize_runtime, router
from app.api.analytics import router as analytics_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize optional components without making ASGI startup fatal."""
    initialize_runtime()
    print("RouteCache startup complete")
    yield
    verifier = getattr(routes_module.decision_policy, "verifier", None)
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