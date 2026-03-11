"""
RAG Retriever.

Given a user query, embeds it and retrieves the most relevant documents
(Swagger endpoints, internal docs) from the vector store.

Results are formatted into a context block ready to be injected into an LLM prompt.
"""

from typing import List, Optional

from app.retrieval.vector_store import get_vector_store
from app.retrieval.embeddings import get_embedder
from app.config import get_settings
from app.observability.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


# Keywords that indicate the user wants a full listing or count, not just
# the most relevant document.  Checked case-insensitively.
_AGGREGATE_PATTERNS = (
    "how many", "list all", "listar todos", "listar todas", "lista todos", "lista todas",
    "all endpoints", "todos los endpoint", "todas las rutas",
    "enumerate", "enumerar", "show all", "mostrar todos", "mostrar todas",
    "what endpoints", "qué endpoints", "que endpoints",
    "which endpoints", "qué rutas", "que rutas",
    "total de endpoints", "total of endpoints", "complete list", "lista completa de endpoints",
)

# If the query is about Jira tickets/issues it should NEVER trigger a full
# RAG scroll — the Jira tools handle those queries directly.
_JIRA_PATTERNS = (
    "ticket", "tickets", "issue", "issues", "jira", "sprint", "story", "stories",
    "tarea", "tareas", "historia", "historias", "bug", "bugs",
)

# Hard cap on the number of documents returned by scroll_all to avoid
# overwhelming the LLM context / burning too many tokens.
_SCROLL_ALL_MAX = 30


class RAGRetriever:
    """Retrieve and format context from the vector store."""

    def __init__(self, top_k: int = 10, score_threshold: float = 0.55):
        self.top_k = top_k
        self.score_threshold = score_threshold

    @staticmethod
    def _is_aggregate_query(query: str) -> bool:
        """Return True when the query asks to count or enumerate all RAG documents.

        Jira-related queries are explicitly excluded: they are handled by the
        Jira tools and should NOT trigger a full scroll of the vector store.
        """
        q = query.lower()
        # Exclude Jira queries — handled by tool-calling, not RAG scroll
        if any(pattern in q for pattern in _JIRA_PATTERNS):
            return False
        return any(pattern in q for pattern in _AGGREGATE_PATTERNS)

    async def retrieve(
        self,
        query: str,
        collections: Optional[List[str]] = None,
        service_filter: Optional[str] = None,
    ) -> str:
        """
        Retrieve relevant context for *query*.

        Parameters
        ----------
        query:
            The user's natural-language question.
        collections:
            Which Qdrant collections to search. Defaults to all known collections.
        service_filter:
            Restrict results to a specific service name (Swagger).

        Returns
        -------
        A formatted string suitable for injection into an LLM prompt.
        """
        if collections is None:
            collections = [
                settings.QDRANT_COLLECTION_SWAGGER,
                settings.QDRANT_COLLECTION_DOCS,
            ]

        vs = get_vector_store()
        filter_payload = {"service": service_filter} if service_filter else None

        # ------------------------------------------------------------------
        # Aggregate queries: return every document without similarity filter
        #   so the LLM can count / enumerate everything.
        # ------------------------------------------------------------------
        if self._is_aggregate_query(query):
            all_results: List[dict] = []
            for collection in collections:
                try:
                    hits = vs.scroll_all(
                        collection=collection,
                        filter_payload=filter_payload,
                    )
                    for h in hits:
                        h["_collection"] = collection
                    all_results.extend(hits)
                except Exception as exc:
                    logger.warning("retrieval_scroll_error", collection=collection, error=str(exc))

            # Cap results to avoid flooding the LLM context with too many tokens
            all_results = all_results[:_SCROLL_ALL_MAX]
            logger.info(
                "rag_retrieved_all",
                query_len=len(query),
                hits=len(all_results),
            )
            return self._format_context_compact(all_results)

        # ------------------------------------------------------------------
        # Normal similarity search
        # ------------------------------------------------------------------
        embedder = get_embedder()

        query_vector = await embedder.embed(query)

        all_results = []
        for collection in collections:
            try:
                hits = vs.search(
                    collection=collection,
                    query_vector=query_vector,
                    top_k=self.top_k,
                    score_threshold=self.score_threshold,
                    filter_payload=filter_payload,
                )
                for h in hits:
                    h["_collection"] = collection
                all_results.extend(hits)
            except Exception as exc:
                logger.warning("retrieval_error", collection=collection, error=str(exc))

        if not all_results:
            return ""

        # Sort by score descending and keep top_k overall
        all_results.sort(key=lambda x: x.get("_score", 0), reverse=True)
        top_results = all_results[: self.top_k]

        logger.info(
            "rag_retrieved",
            query_len=len(query),
            hits=len(top_results),
        )

        return self._format_context(top_results)

    @staticmethod
    def _truncate_context(context: str, max_chars: int = 2500) -> str:
        """Hard-cap context length so small models (phi3 4k ctx) don't overflow."""
        if len(context) <= max_chars:
            return context
        return context[:max_chars] + "\n\n[Context truncated to fit model window]"


    @staticmethod
    def _format_context(results: List[dict]) -> str:
        lines = ["## Retrieved Context\n"]
        for i, r in enumerate(results, 1):
            score = r.get("_score", 0)
            collection = r.get("_collection", "unknown")
            text = r.get("text", "")
            source = r.get("source", r.get("service", "unknown"))
            lines.append(
                f"### [{i}] Source: {source} | Collection: {collection} | Score: {score:.3f}\n"
                f"{text}\n"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_context_compact(results: List[dict]) -> str:
        """
        Compact one-line-per-item format for aggregate queries.

        Avoids blowing up the LLM context window when there are many documents.
        Groups results by service so the LLM can count and enumerate accurately.
        """
        if not results:
            return ""

        # Group by service
        by_service: dict = {}
        for r in results:
            svc = r.get("service", r.get("source", "unknown"))
            by_service.setdefault(svc, []).append(r)

        lines = [f"## Complete Index ({len(results)} items total)\n"]
        for svc, items in by_service.items():
            lines.append(f"\n### Service: {svc} ({len(items)} endpoints)\n")
            for r in items:
                method = r.get("method", "").upper()
                path = r.get("path", "")
                summary = r.get("summary", r.get("text", "")[:120])
                if method and path:
                    lines.append(f"- {method} {path} — {summary}")
                else:
                    lines.append(f"- {summary}")
        return "\n".join(lines)
