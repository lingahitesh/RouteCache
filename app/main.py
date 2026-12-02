from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.routes import initialize_runtime, router

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize optional components without making ASGI startup fatal."""
    initialize_runtime()
    print("RouteCache startup complete")
    yield
    print("RouteCache shutdown")

app = FastAPI(
    title="RouteCache",
    description="Verified semantic caching and risk-adaptive routing",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)