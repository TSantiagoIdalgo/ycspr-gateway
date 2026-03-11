"""
Request/response logging middleware.
Logs: method, path, status_code, latency, user agent.
"""

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.observability.metrics import REQUESTS_TOTAL, REQUEST_LATENCY

logger = structlog.get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.perf_counter()
        response = await call_next(request)
        latency = time.perf_counter() - start

        logger.info(
            "request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=round(latency * 1000, 2),
            user_agent=request.headers.get("user-agent", ""),
        )

        REQUESTS_TOTAL.labels(
            endpoint=request.url.path,
            method=request.method,
            status_code=str(response.status_code),
        ).inc()
        REQUEST_LATENCY.labels(endpoint=request.url.path).observe(latency)

        response.headers["X-Request-ID"] = request_id
        return response
