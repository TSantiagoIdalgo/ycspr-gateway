"""
Embeddings via OpenAI text-embedding-3-small.

Uses the same httpx pattern as the rest of the codebase — no extra packages
needed.  The output dimension is set to EMBEDDING_DIM (768 by default) for
compatibility with existing Qdrant collections.

Embeddings are cached in-process (LRU, 2 048 entries) so repeated or similar
queries don't pay the round-trip cost.
"""

import hashlib
from functools import lru_cache
from typing import List

import httpx

from app.config import get_settings
from app.observability.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

_OPENAI_EMBED_URL = "https://api.openai.com/v1/embeddings"
_EMBED_MODEL = "text-embedding-3-small"

# In-process cache: maps (model, text_hash) → vector.
_embed_cache: dict = {}
_EMBED_CACHE_MAXSIZE = 2048


class EmbeddingClient:
    """Async client for OpenAI embeddings API."""

    def __init__(self):
        key = settings.OPENAI_API_KEY
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is required for embeddings (text-embedding-3-small)."
            )
        self._dim = settings.EMBEDDING_DIM
        self._http = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            timeout=30,
        )

    async def embed(self, text: str) -> List[float]:
        """Return the embedding vector for a single piece of text."""
        cache_key = (_EMBED_MODEL, hashlib.md5(text.encode()).hexdigest())
        if cache_key in _embed_cache:
            logger.debug("embedding_cache_hit", model=_EMBED_MODEL)
            return _embed_cache[cache_key]

        payload = {"model": _EMBED_MODEL, "input": text, "dimensions": self._dim}
        try:
            resp = await self._http.post(_OPENAI_EMBED_URL, json=payload)
            resp.raise_for_status()
            vector = resp.json()["data"][0]["embedding"]
        except httpx.HTTPError as exc:
            logger.error("embedding_error", model=_EMBED_MODEL, error=str(exc))
            raise RuntimeError(f"Embedding failed: {exc}") from exc

        if len(_embed_cache) >= _EMBED_CACHE_MAXSIZE:
            del _embed_cache[next(iter(_embed_cache))]
        _embed_cache[cache_key] = vector
        return vector

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts in a single API call (more efficient than embed() loop)."""
        if not texts:
            return []

        # Return fully-cached result when possible
        keys = [(_EMBED_MODEL, hashlib.md5(t.encode()).hexdigest()) for t in texts]
        if all(k in _embed_cache for k in keys):
            return [_embed_cache[k] for k in keys]

        payload = {"model": _EMBED_MODEL, "input": texts, "dimensions": self._dim}
        try:
            resp = await self._http.post(_OPENAI_EMBED_URL, json=payload)
            resp.raise_for_status()
            items = resp.json()["data"]
            vectors = [item["embedding"] for item in sorted(items, key=lambda x: x["index"])]
        except httpx.HTTPError as exc:
            logger.error("embedding_batch_error", model=_EMBED_MODEL, error=str(exc))
            raise RuntimeError(f"Batch embedding failed: {exc}") from exc

        for k, v in zip(keys, vectors):
            if len(_embed_cache) >= _EMBED_CACHE_MAXSIZE:
                del _embed_cache[next(iter(_embed_cache))]
            _embed_cache[k] = v

        return vectors

    async def close(self):
        await self._http.aclose()


@lru_cache(maxsize=1)
def get_embedder() -> EmbeddingClient:
    return EmbeddingClient()
