"""
Swagger / OpenAPI specification indexer.

Parses an OpenAPI 3.x or Swagger 2.x spec (JSON or YAML), splits it into
per-endpoint chunks and indexes them into the Qdrant vector store.

Each indexed chunk represents one API endpoint and contains:
  - method + path
  - summary and description
  - parameter names and schemas
  - response schema summary
"""

import json
import uuid
from typing import Any, Dict, List, Tuple

import yaml

from app.retrieval.vector_store import get_vector_store
from app.retrieval.embeddings import get_embedder
from app.config import get_settings
from app.observability.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


class SwaggerIndexer:
    """Ingest an OpenAPI/Swagger specification into the vector store."""

    async def ingest(
        self,
        content: bytes,
        filename: str,
        service_name: str,
    ) -> int:
        """
        Parse *content*, split into endpoint chunks, embed and store them.

        Returns the number of chunks indexed.
        """
        spec = self._parse(content, filename)
        chunks = self._extract_chunks(spec, service_name)

        if not chunks:
            raise ValueError("No endpoints found in the provided spec.")

        embedder = get_embedder()
        vs = get_vector_store()

        texts = [c["text"] for c in chunks]
        vectors = await embedder.embed_batch(texts)

        points = [
            {
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{service_name}:{c['method']}:{c['path']}")),
                "vector": vector,
                "payload": {
                    "service": service_name,
                    "method": c["method"],
                    "path": c["path"],
                    "summary": c["summary"],
                    "text": c["text"],
                    "tags": c.get("tags", []),
                },
            }
            for c, vector in zip(chunks, vectors)
        ]

        vs.upsert(settings.QDRANT_COLLECTION_SWAGGER, points)
        logger.info("swagger_indexed", service=service_name, chunks=len(points))
        return len(points)

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse(content: bytes, filename: str) -> Dict[str, Any]:
        text = content.decode("utf-8", errors="replace")
        if filename.endswith((".yaml", ".yml")):
            return yaml.safe_load(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return yaml.safe_load(text)

    # ------------------------------------------------------------------
    # Chunk extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_chunks(spec: Dict[str, Any], service_name: str) -> List[Dict[str, Any]]:
        """Return one dict per endpoint in *spec*."""
        paths = spec.get("paths", {})
        chunks: List[Dict[str, Any]] = []

        http_methods = {"get", "post", "put", "patch", "delete", "options", "head"}

        for path, path_item in paths.items():
            if not isinstance(path_item, dict):
                continue
            for method, operation in path_item.items():
                if method.lower() not in http_methods:
                    continue
                if not isinstance(operation, dict):
                    continue

                summary = operation.get("summary", "")
                description = operation.get("description", "")
                tags = operation.get("tags", [])

                # Build parameter summary
                params_text = ""
                for param in operation.get("parameters", []):
                    params_text += (
                        f"\n  - {param.get('name', '?')} "
                        f"({param.get('in', '?')}, "
                        f"{'required' if param.get('required') else 'optional'}): "
                        f"{param.get('description', '')}"
                    )

                # Request body
                body_text = ""
                if "requestBody" in operation:
                    body_text = "\nRequest body: " + json.dumps(
                        operation["requestBody"], indent=None
                    )[:300]

                # Responses
                responses_text = ""
                for status, resp in operation.get("responses", {}).items():
                    resp_desc = resp.get("description", "") if isinstance(resp, dict) else ""
                    responses_text += f"\n  {status}: {resp_desc}"

                text = (
                    f"Service: {service_name}\n"
                    f"Endpoint: {method.upper()} {path}\n"
                    f"Summary: {summary}\n"
                    f"Description: {description}\n"
                    f"Tags: {', '.join(tags)}\n"
                    f"Parameters:{params_text or ' none'}\n"
                    f"{body_text}"
                    f"Responses:{responses_text or ' none'}"
                ).strip()

                chunks.append({
                    "method": method.upper(),
                    "path": path,
                    "summary": summary,
                    "tags": tags,
                    "text": text,
                })

        return chunks
