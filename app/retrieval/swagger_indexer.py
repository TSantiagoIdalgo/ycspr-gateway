"""
Swagger / OpenAPI specification indexer.

Parses an OpenAPI 3.x or Swagger 2.x spec (JSON or YAML), splits it into
per-endpoint chunks and indexes them into the Qdrant vector store.

Each indexed chunk represents one API endpoint and contains:
  - method + path
  - operationId
  - summary and description
  - full parameter list with schemas
  - request body schema
  - response codes and schemas
  - base URL (from servers[] or host+basePath)
"""

import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

import yaml

from app.retrieval.vector_store import get_vector_store
from app.retrieval.embeddings import get_embedder
from app.config import get_settings
from app.observability.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

# Max chars for request body schema to avoid bloating the embedding text
_BODY_MAX_CHARS = 800
# Max chars for response schemas per status code
_RESPONSE_SCHEMA_MAX_CHARS = 400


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
        base_url = self._extract_base_url(spec)
        chunks = self._extract_chunks(spec, service_name, base_url)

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
                    "operation_id": c.get("operation_id", ""),
                    "tags": c.get("tags", []),
                    "base_url": base_url,
                    "text": c["text"],
                },
            }
            for c, vector in zip(chunks, vectors)
        ]

        vs.upsert(settings.QDRANT_COLLECTION_SWAGGER, points)
        logger.info("swagger_indexed", service=service_name, chunks=len(points), base_url=base_url)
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
    # Base URL extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_base_url(spec: Dict[str, Any]) -> str:
        """Extract the base URL from OpenAPI 3.x servers[] or Swagger 2.x host+basePath."""
        # OpenAPI 3.x
        servers = spec.get("servers", [])
        if servers and isinstance(servers, list):
            url = servers[0].get("url", "")
            if url:
                return url.rstrip("/")

        # Swagger 2.x
        host = spec.get("host", "")
        base_path = spec.get("basePath", "/")
        schemes = spec.get("schemes", ["https"])
        if host:
            scheme = schemes[0] if schemes else "https"
            return f"{scheme}://{host}{base_path}".rstrip("/")

        return ""

    # ------------------------------------------------------------------
    # Chunk extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _schema_to_text(schema: Any, max_chars: int = _BODY_MAX_CHARS) -> str:
        """Render a JSON schema to a compact readable string."""
        if not schema:
            return ""
        try:
            text = json.dumps(schema, indent=None, ensure_ascii=False)
            if len(text) > max_chars:
                text = text[:max_chars] + "..."
            return text
        except Exception:
            return str(schema)[:max_chars]

    @classmethod
    def _param_to_text(cls, param: Dict[str, Any]) -> str:
        """Render a single parameter to a compact text line."""
        name = param.get("name", "?")
        location = param.get("in", "?")
        required = "required" if param.get("required") else "optional"
        description = param.get("description", "")
        schema = param.get("schema", {})

        type_info = ""
        if schema:
            ptype = schema.get("type", "")
            enum_vals = schema.get("enum", [])
            default = schema.get("default")
            parts = []
            if ptype:
                parts.append(ptype)
            if enum_vals:
                parts.append(f"enum: {enum_vals}")
            if default is not None:
                parts.append(f"default: {default}")
            type_info = f" [{', '.join(parts)}]" if parts else ""
        elif param.get("type"):
            type_info = f" [{param.get('type')}]"

        line = f"  - {name} ({location}, {required}){type_info}"
        if description:
            line += f": {description}"
        return line

    @classmethod
    def _extract_request_body_text(cls, request_body: Dict[str, Any]) -> str:
        """Extract readable text from a requestBody object."""
        if not request_body:
            return ""
        description = request_body.get("description", "")
        required = "required" if request_body.get("required") else "optional"
        content = request_body.get("content", {})

        # Find the first content type (prefer application/json)
        schema_text = ""
        for ct in ["application/json", "application/x-www-form-urlencoded", "multipart/form-data"]:
            if ct in content:
                schema = content[ct].get("schema", {})
                # Extract properties summary
                if "properties" in schema:
                    props = schema["properties"]
                    req_fields = schema.get("required", [])
                    prop_lines = []
                    for prop_name, prop_schema in list(props.items())[:15]:
                        prop_type = prop_schema.get("type", "object")
                        prop_desc = prop_schema.get("description", "")
                        is_req = "required" if prop_name in req_fields else "optional"
                        prop_lines.append(f"    - {prop_name} ({prop_type}, {is_req}): {prop_desc}")
                    schema_text = "\n".join(prop_lines)
                    if len(props) > 15:
                        schema_text += f"\n    ... ({len(props) - 15} more properties)"
                elif "items" in schema:
                    # Array type
                    schema_text = f"Array of: {cls._schema_to_text(schema['items'], _BODY_MAX_CHARS // 2)}"
                else:
                    schema_text = cls._schema_to_text(schema, _BODY_MAX_CHARS)
                break
        else:
            # Use first content type available
            for ct, ct_content in content.items():
                schema = ct_content.get("schema", {})
                schema_text = cls._schema_to_text(schema, _BODY_MAX_CHARS)
                break

        result = f"Request body ({required})"
        if description:
            result += f": {description}"
        if schema_text:
            result += f"\n{schema_text}"
        return result

    @classmethod
    def _extract_response_text(cls, responses: Dict[str, Any]) -> str:
        """Extract readable text from a responses object."""
        if not responses:
            return ""
        lines = []
        for status, resp in responses.items():
            if not isinstance(resp, dict):
                continue
            desc = resp.get("description", "")
            schema_text = ""
            content = resp.get("content", {})
            for ct in ["application/json", "text/plain", "*/*"]:
                if ct in content:
                    schema = content[ct].get("schema", {})
                    if schema:
                        if "properties" in schema:
                            props = list(schema["properties"].keys())[:5]
                            schema_text = f" → {{{', '.join(props)}}}"
                            if len(schema["properties"]) > 5:
                                schema_text += "..."
                        elif schema.get("type") == "array":
                            schema_text = " → array"
                        else:
                            schema_text = f" → {schema.get('type', '')}"
                    break
            # Swagger 2.x inline schema
            if not schema_text and "schema" in resp:
                schema_text = " → " + cls._schema_to_text(resp["schema"], _RESPONSE_SCHEMA_MAX_CHARS)

            line = f"  {status}: {desc}{schema_text}"
            lines.append(line)
        return "\n".join(lines)

    @classmethod
    def _extract_chunks(cls, spec: Dict[str, Any], service_name: str, base_url: str = "") -> List[Dict[str, Any]]:
        """Return one dict per endpoint in *spec* with rich parameter/schema details."""
        paths = spec.get("paths", {})
        chunks: List[Dict[str, Any]] = []

        http_methods = {"get", "post", "put", "patch", "delete", "options", "head"}

        # Collect path-level parameters (shared across methods)
        for path, path_item in paths.items():
            if not isinstance(path_item, dict):
                continue

            path_level_params = path_item.get("parameters", [])

            for method, operation in path_item.items():
                if method.lower() not in http_methods:
                    continue
                if not isinstance(operation, dict):
                    continue

                summary = operation.get("summary", "")
                description = operation.get("description", "")
                tags = operation.get("tags", [])
                operation_id = operation.get("operationId", "")

                # Merge path-level params with operation-level params
                all_params = list(path_level_params) + list(operation.get("parameters", []))
                # De-duplicate by (name, in)
                seen_params = set()
                deduped_params = []
                for p in all_params:
                    key = (p.get("name"), p.get("in"))
                    if key not in seen_params:
                        seen_params.add(key)
                        deduped_params.append(p)

                params_text = "\n".join(cls._param_to_text(p) for p in deduped_params) if deduped_params else "none"

                # Request body
                body_text = ""
                if "requestBody" in operation:
                    body_text = "\n" + cls._extract_request_body_text(operation["requestBody"])

                # Responses
                responses_text = cls._extract_response_text(operation.get("responses", {}))

                # Build base_url line
                base_url_line = f"Base URL: {base_url}\n" if base_url else ""

                text = (
                    f"Service: {service_name}\n"
                    f"{base_url_line}"
                    f"Endpoint: {method.upper()} {path}\n"
                    f"OperationId: {operation_id}\n"
                    f"Summary: {summary}\n"
                    f"Description: {description}\n"
                    f"Tags: {', '.join(tags)}\n"
                    f"Parameters:\n{params_text}\n"
                    f"{body_text}\n"
                    f"Responses:\n{responses_text}"
                ).strip()

                chunks.append({
                    "method": method.upper(),
                    "path": path,
                    "summary": summary,
                    "operation_id": operation_id,
                    "tags": tags,
                    "text": text,
                })

        return chunks
