from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.routes import router

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context for startup/shutdown. Fix 2.5."""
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