"""
Prometheus metrics for AI Gateway.
Exposes /metrics endpoint and tracks key operational indicators.
"""

from typing import Any

from fastapi import FastAPI
from prometheus_client import (
    Counter,
    Histogram,
    make_asgi_app,
    REGISTRY,
)

# ---------------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------------

REQUESTS_TOTAL = Counter(
    "ai_gateway_requests_total",
    "Total number of requests received by the gateway",
    ["endpoint", "method", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "ai_gateway_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
)

LLM_CALLS_TOTAL = Counter(
    "ai_gateway_llm_calls_total",
    "Total LLM invocations",
    ["provider"],  # "local" | "openai" | "anthropic"
)

LLM_LATENCY = Histogram(
    "ai_gateway_llm_latency_seconds",
    "LLM response latency",
    ["provider"],
    buckets=[1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0],
)

ROUTING_DECISIONS = Counter(
    "ai_gateway_routing_decisions_total",
    "Routing decisions made by the classifier",
    ["destination"],  # "local" | "external"
)

TOOL_CALLS_TOTAL = Counter(
    "ai_gateway_tool_calls_total",
    "Number of tool executions",
    ["tool_name", "status"],  # status: success | error
)

CONTENT_FILTER_BLOCKS = Counter(
    "ai_gateway_content_filter_blocks_total",
    "Requests blocked by the content security filter",
)


def init_metrics(app: FastAPI) -> None:
    """Mount the Prometheus ASGI app at /metrics."""
    metrics_app = make_asgi_app(registry=REGISTRY)
    app.mount("/metrics", metrics_app)
