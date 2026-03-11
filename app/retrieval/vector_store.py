"""
Qdrant vector store wrapper.

Provides a thin abstraction over the Qdrant client so that the rest of the
codebase does not depend directly on the qdrant_client library.
"""

from functools import lru_cache
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from app.config import get_settings
from app.observability.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


class VectorStore:
    """
    Abstraction layer on top of Qdrant.

    All vector operations (upsert, search, delete) go through this class.
    """

    def __init__(self):
        self._client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            prefer_grpc=False,
        )
        logger.info(
            "vector_store_connected",
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
        )

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collections(self) -> None:
        """Create the required collections if they don't exist yet."""
        for collection_name in (
            settings.QDRANT_COLLECTION_SWAGGER,
            settings.QDRANT_COLLECTION_DOCS,
        ):
            self._ensure_collection(collection_name)

    def _ensure_collection(self, name: str) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if name not in existing:
            self._client.create_collection(
                collection_name=name,
                vectors_config=qdrant_models.VectorParams(
                    size=settings.EMBEDDING_DIM,
                    distance=qdrant_models.Distance.COSINE,
                ),
            )
            logger.info("collection_created", name=name)
        else:
            logger.debug("collection_exists", name=name)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def upsert(self, collection: str, points: List[Dict[str, Any]]) -> None:
        """
        Upsert a list of point dicts into *collection*.

        Each point must have: id (str | int), vector (list[float]), payload (dict).
        """
        qdrant_points = [
            qdrant_models.PointStruct(
                id=self._safe_id(p["id"]),
                vector=p["vector"],
                payload=p.get("payload", {}),
            )
            for p in points
        ]
        self._client.upsert(collection_name=collection, points=qdrant_points)
        logger.debug("vector_store_upsert", collection=collection, count=len(points))

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        collection: str,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: float = 0.5,
        filter_payload: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search against *collection*.

        Returns a list of payload dicts with an added ``_score`` field.
        Compatible with qdrant-client >= 1.12 (uses query_points).
        """
        query_filter = None
        if filter_payload:
            must = [
                qdrant_models.FieldCondition(
                    key=k,
                    match=qdrant_models.MatchValue(value=v),
                )
                for k, v in filter_payload.items()
            ]
            query_filter = qdrant_models.Filter(must=must)

        # qdrant-client >= 1.12 removed .search() in favour of .query_points()
        results = self._client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=query_filter,
            with_payload=True,
        )

        # query_points returns a QueryResponse; points are in .points
        points = getattr(results, "points", results)

        return [
            {**hit.payload, "_score": hit.score, "_id": hit.id}
            for hit in points
        ]

    def scroll_all(
        self,
        collection: str,
        filter_payload: Optional[Dict[str, Any]] = None,
        page_size: int = 500,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve ALL points from *collection* without similarity scoring.

        Useful for aggregate queries (count, list-all) where semantic search
        would miss most documents.  Pages automatically until exhausted.
        """
        query_filter = None
        if filter_payload:
            must = [
                qdrant_models.FieldCondition(
                    key=k,
                    match=qdrant_models.MatchValue(value=v),
                )
                for k, v in filter_payload.items()
            ]
            query_filter = qdrant_models.Filter(must=must)

        all_records: List[Dict[str, Any]] = []
        offset = None

        while True:
            records, next_offset = self._client.scroll(
                collection_name=collection,
                scroll_filter=query_filter,
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            all_records.extend(
                {**r.payload, "_score": 1.0, "_id": r.id} for r in records
            )
            if next_offset is None or len(records) < page_size:
                break
            offset = next_offset

        logger.debug("vector_store_scroll_all", collection=collection, count=len(all_records))
        return all_records

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_by_payload(self, collection: str, key: str, value: Any) -> None:
        self._client.delete(
            collection_name=collection,
            points_selector=qdrant_models.FilterSelector(
                filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key=key,
                            match=qdrant_models.MatchValue(value=value),
                        )
                    ]
                )
            ),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_id(raw_id: Any) -> Any:
        """
        Convert raw IDs to a format Qdrant accepts.

        UUID strings are returned as uuid.UUID objects (natively supported by
        Qdrant and stable across process restarts).  Plain integers are passed
        through.  Anything else is hashed *deterministically* via SHA-1 (the
        same algorithm underlying uuid.uuid5) so that re-indexing produces
        the same IDs and upsert deduplication works correctly.

        NOTE: Python's built-in hash() is NOT used here — it is randomised per
        process since Python 3.3 and would produce different IDs on every run.
        """
        import uuid as _uuid
        if isinstance(raw_id, int):
            return raw_id
        if isinstance(raw_id, _uuid.UUID):
            return raw_id
        try:
            # UUID string → stable UUID object
            return _uuid.UUID(str(raw_id))
        except (ValueError, AttributeError):
            # Fallback: deterministic SHA-1 based UUID5
            return _uuid.uuid5(_uuid.NAMESPACE_URL, str(raw_id))


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    return VectorStore()
