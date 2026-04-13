"""
Swagger / OpenAPI Tool Suite.

Provides the following tools:
  - swagger_search_endpoints  : Semantic (RAG) search over indexed API specs
  - swagger_list_services     : List all indexed services/APIs
  - swagger_list_endpoints    : List ALL endpoints for a specific service (no similarity filter)
  - swagger_get_endpoint      : Get exact details of one endpoint by service+method+path

All tools operate over Qdrant collections populated by the SwaggerIndexer.
"""

from typing import Any, Dict, List, Optional

from app.tools.base import BaseTool, ToolParameter, tool_registry
from app.retrieval.retriever import RAGRetriever
from app.retrieval.vector_store import get_vector_store
from app.config import get_settings
from app.observability.logger import get_logger
from app.observability.metrics import TOOL_CALLS_TOTAL

settings = get_settings()
logger = get_logger(__name__)

_retriever = RAGRetriever(top_k=10, score_threshold=0.50)

# Hard cap for list_endpoints to avoid flooding the context
_LIST_ENDPOINTS_MAX = 100


# ---------------------------------------------------------------------------
# Tool: Semantic Search (RAG)
# ---------------------------------------------------------------------------

class SwaggerSearchTool(BaseTool):
    """Search indexed OpenAPI/Swagger specifications for relevant endpoints."""

    name = "swagger_search_endpoints"
    description = (
        "Search the indexed API documentation (OpenAPI/Swagger specs) for relevant endpoints "
        "using semantic similarity. "
        "Use this when the user asks about available API endpoints, how to call a service, "
        "what parameters an endpoint accepts, or what a service exposes. "
        "For listing ALL endpoints of a service use swagger_list_endpoints instead."
    )
    parameters = [
        ToolParameter(
            "query",
            "Natural language description of the API operation you are looking for",
        ),
        ToolParameter(
            "service",
            "Optional: restrict search to a specific service name (e.g. 'YATT', 'YIB')",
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


# ---------------------------------------------------------------------------
# Tool: List Services
# ---------------------------------------------------------------------------

class SwaggerListServicesTool(BaseTool):
    """List all API services/specs that have been indexed into the vector store."""

    name = "swagger_list_services"
    description = (
        "List all API services (Swagger/OpenAPI specs) that are currently indexed. "
        "Use this when the user asks which APIs are available, what services are documented, "
        "or before calling swagger_list_endpoints to get the exact service name."
    )
    parameters = []

    async def run(self, **_: Any) -> Dict[str, Any]:
        try:
            vs = get_vector_store()
            all_docs = vs.scroll_all(collection=settings.QDRANT_COLLECTION_SWAGGER)

            # Aggregate by service name
            by_service: Dict[str, int] = {}
            base_urls: Dict[str, str] = {}
            for doc in all_docs:
                svc = doc.get("service", "unknown")
                by_service[svc] = by_service.get(svc, 0) + 1
                if svc not in base_urls and doc.get("base_url"):
                    base_urls[svc] = doc["base_url"]

            services = [
                {
                    "service": svc,
                    "endpoint_count": count,
                    "base_url": base_urls.get(svc, ""),
                }
                for svc, count in sorted(by_service.items())
            ]

            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("swagger_list_services", count=len(services))
            return {
                "services": services,
                "total_services": len(services),
                "total_endpoints": sum(by_service.values()),
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("swagger_list_services_error", error=str(exc))
            return {"error": str(exc), "services": []}


# ---------------------------------------------------------------------------
# Tool: List All Endpoints for a Service
# ---------------------------------------------------------------------------

class SwaggerListEndpointsTool(BaseTool):
    """List every endpoint in a specific indexed API service."""

    name = "swagger_list_endpoints"
    description = (
        "List ALL endpoints available in a specific indexed API service, without similarity filtering. "
        "Use this when the user wants a complete list of endpoints for a service "
        "(e.g. 'show me all endpoints of YATT', 'what routes does YIB expose?'). "
        "Call swagger_list_services first if you are unsure of the exact service name."
    )
    parameters = [
        ToolParameter(
            "service",
            "Exact service name as returned by swagger_list_services (e.g. 'YATT', 'YIB')",
        ),
    ]

    async def run(self, service: str, **_: Any) -> Dict[str, Any]:
        try:
            vs = get_vector_store()
            docs = vs.scroll_all(
                collection=settings.QDRANT_COLLECTION_SWAGGER,
                filter_payload={"service": service},
            )

            if not docs:
                TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
                return {
                    "service": service,
                    "endpoints": [],
                    "total": 0,
                    "hint": f"No endpoints found for service '{service}'. Use swagger_list_services to see available services.",
                }

            # Sort by method then path for readability
            docs.sort(key=lambda d: (d.get("path", ""), d.get("method", "")))

            endpoints = [
                {
                    "method": d.get("method", ""),
                    "path": d.get("path", ""),
                    "summary": d.get("summary", ""),
                    "operation_id": d.get("operation_id", ""),
                    "tags": d.get("tags", []),
                }
                for d in docs[:_LIST_ENDPOINTS_MAX]
            ]

            base_url = docs[0].get("base_url", "") if docs else ""

            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("swagger_list_endpoints", service=service, count=len(endpoints))
            return {
                "service": service,
                "base_url": base_url,
                "endpoints": endpoints,
                "total": len(docs),
                "showing": len(endpoints),
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("swagger_list_endpoints_error", error=str(exc))
            return {"error": str(exc), "endpoints": []}


# ---------------------------------------------------------------------------
# Tool: Get Exact Endpoint Detail
# ---------------------------------------------------------------------------

class SwaggerGetEndpointTool(BaseTool):
    """Get full details of a specific endpoint by service, method, and path."""

    name = "swagger_get_endpoint"
    description = (
        "Get the complete details (parameters, request body, responses) of a specific API endpoint "
        "identified by service name, HTTP method, and path. "
        "Use this when the user asks about the exact signature of a known endpoint, "
        "e.g. 'what parameters does POST /api/orders accept in YATT?' or "
        "'show me the response schema of GET /api/users in YIB'."
    )
    parameters = [
        ToolParameter(
            "service",
            "Service name as returned by swagger_list_services (e.g. 'YATT', 'YIB')",
        ),
        ToolParameter(
            "method",
            "HTTP method in uppercase (GET, POST, PUT, PATCH, DELETE)",
            enum=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        ),
        ToolParameter(
            "path",
            "API path as it appears in the spec (e.g. '/api/orders', '/api/v1/users/{id}')",
        ),
    ]

    async def run(self, service: str, method: str, path: str, **_: Any) -> Dict[str, Any]:
        try:
            vs = get_vector_store()
            # Exact match on service + method + path
            docs = vs.scroll_all(
                collection=settings.QDRANT_COLLECTION_SWAGGER,
                filter_payload={
                    "service": service,
                    "method": method.upper(),
                    "path": path,
                },
            )

            if not docs:
                # Try case-insensitive method fallback
                for m in ["GET", "POST", "PUT", "PATCH", "DELETE"]:
                    if m != method.upper():
                        alt = vs.scroll_all(
                            collection=settings.QDRANT_COLLECTION_SWAGGER,
                            filter_payload={"service": service, "method": m, "path": path},
                        )
                        if alt:
                            docs = alt
                            break

            if not docs:
                TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
                return {
                    "found": False,
                    "hint": (
                        f"Endpoint {method.upper()} {path} not found in service '{service}'. "
                        "Use swagger_list_endpoints to see all available paths."
                    ),
                }

            doc = docs[0]
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("swagger_get_endpoint", service=service, method=method, path=path)
            return {
                "found": True,
                "service": doc.get("service"),
                "base_url": doc.get("base_url", ""),
                "method": doc.get("method"),
                "path": doc.get("path"),
                "summary": doc.get("summary", ""),
                "operation_id": doc.get("operation_id", ""),
                "tags": doc.get("tags", []),
                "full_documentation": doc.get("text", ""),
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("swagger_get_endpoint_error", error=str(exc))
            return {"error": str(exc), "found": False}


# ---------------------------------------------------------------------------
# Register all tools
# ---------------------------------------------------------------------------

tool_registry.register(SwaggerSearchTool())
tool_registry.register(SwaggerListServicesTool())
tool_registry.register(SwaggerListEndpointsTool())
tool_registry.register(SwaggerGetEndpointTool())
