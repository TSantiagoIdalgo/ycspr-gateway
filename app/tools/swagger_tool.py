"""
Swagger / OpenAPI Tool.

Allows the LLM to query the indexed API specifications via semantic search.
This is the tool interface on top of the RAG retrieval for Swagger documents.
"""

from typing import Any, Dict, Optional

from app.tools.base import BaseTool, ToolParameter, tool_registry
from app.retrieval.retriever import RAGRetriever
from app.config import get_settings
from app.observability.logger import get_logger
from app.observability.metrics import TOOL_CALLS_TOTAL

settings = get_settings()
logger = get_logger(__name__)

_retriever = RAGRetriever(top_k=5, score_threshold=0.55)


class SwaggerSearchTool(BaseTool):
    """Search indexed OpenAPI/Swagger specifications for relevant endpoints."""

    name = "swagger_search_endpoints"
    description = (
        "Search the indexed API documentation (OpenAPI/Swagger specs) for relevant endpoints. "
        "Use this when the user asks about available API endpoints, how to call a service, "
        "what parameters an endpoint accepts, or what a service exposes."
    )
    parameters = [
        ToolParameter(
            "query",
            "Natural language description of the API operation you are looking for",
        ),
        ToolParameter(
            "service",
            "Optional: restrict search to a specific service name",
            required=False,
        ),
    ]

    async def run(self, query: str, service: Optional[str] = None) -> Dict[str, Any]:
        try:
            context = await _retriever.retrieve(
                query=query,
                collections=[settings.QDRANT_COLLECTION_SWAGGER],
                service_filter=service,
            )
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("swagger_search", query=query, service=service)
            return {"endpoints_context": context or "No relevant endpoints found."}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("swagger_search_error", error=str(exc))
            return {"error": str(exc), "endpoints_context": ""}


# Register
tool_registry.register(SwaggerSearchTool())
