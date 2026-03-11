"""
AI Gateway – FastAPI entry point.

Start with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.api.routes import chat, ingest, health
from app.api.middleware.logging import RequestLoggingMiddleware
from app.api.middleware.auth import APIKeyMiddleware
from app.observability.logger import get_logger
from app.observability.metrics import init_metrics, REQUESTS_TOTAL, REQUEST_LATENCY
from app.retrieval.vector_store import get_vector_store

settings = get_settings()
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan  (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise resources on startup; release on shutdown."""
    logger.info("AI Gateway starting up …")
    # Ensure vector store collections exist
    vs = get_vector_store()
    vs.ensure_collections()
    logger.info("Vector store ready.")
    yield
    logger.info("AI Gateway shutting down.")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Production-ready AI Gateway that routes requests to a local private LLM "
            "or an external LLM provider based on request intent."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Middleware  (order matters: last added = first executed)
    # ------------------------------------------------------------------
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_HOSTS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(RequestLoggingMiddleware)
    application.add_middleware(APIKeyMiddleware)

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    application.include_router(health.router, prefix="/health", tags=["Health"])
    application.include_router(chat.router,   prefix="/chat",   tags=["Chat"])
    application.include_router(ingest.router, prefix="/ingest", tags=["Ingest"])

    # ------------------------------------------------------------------
    # Global exception handler
    # ------------------------------------------------------------------
    @application.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check gateway logs."},
        )

    # ------------------------------------------------------------------
    # Prometheus metrics
    # ------------------------------------------------------------------
    if settings.ENABLE_PROMETHEUS:
        init_metrics(application)

    return application


app = create_app()
