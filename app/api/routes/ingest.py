"""
Ingest routes.

POST /ingest/swagger      – Ingest an OpenAPI / Swagger specification file (upload).
POST /ingest/swagger-url  – Ingest an OpenAPI / Swagger specification from a URL.
POST /ingest/document     – Ingest a plain-text internal document.
"""

from typing import List, Optional

import httpx
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel

from app.retrieval.swagger_indexer import SwaggerIndexer
from app.observability.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)

_swagger_indexer = SwaggerIndexer()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class IngestResponse(BaseModel):
    status: str
    indexed_chunks: int
    collection: str


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

@router.post(
    "/swagger",
    response_model=IngestResponse,
    summary="Ingest an OpenAPI/Swagger specification",
)
async def ingest_swagger(
    file: UploadFile = File(..., description="OpenAPI JSON or YAML file"),
    service_name: Optional[str] = Form(None, description="Human-readable service name"),
):
    """
    Parse and index an OpenAPI spec into the vector database.

    The spec is chunked by endpoint, embedded with the local embedding model
    and stored in Qdrant so that the RAG layer can retrieve relevant endpoints.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    content = await file.read()

    try:
        indexed = await _swagger_indexer.ingest(
            content=content,
            filename=file.filename,
            service_name=service_name or file.filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("swagger_ingest_error", error=str(exc))
        raise HTTPException(status_code=500, detail="Ingestion failed.") from exc

    return IngestResponse(
        status="ok",
        indexed_chunks=indexed,
        collection="swagger_endpoints",
    )


# ---------------------------------------------------------------------------
# Schema for URL-based ingestion
# ---------------------------------------------------------------------------

class SwaggerURLRequest(BaseModel):
    url: str
    service_name: Optional[str] = None


class SwaggerURLBatchRequest(BaseModel):
    sources: List[SwaggerURLRequest]


class SwaggerURLBatchResponse(BaseModel):
    results: List[dict]
    total_chunks: int


@router.post(
    "/swagger-url",
    response_model=SwaggerURLBatchResponse,
    summary="Ingest one or more Swagger/OpenAPI specs from URLs",
)
async def ingest_swagger_url(body: SwaggerURLBatchRequest):
    """
    Download and index OpenAPI specs from remote URLs.

    Accepts a list of {url, service_name} objects. Useful for the Mattermost
    plugin to register its configured Swagger URLs on startup without manual
    file uploads.

    Each URL is downloaded, parsed and upserted into the vector store (safe to
    call multiple times — deduplication is handled by deterministic point IDs).
    """
    if not body.sources:
        raise HTTPException(status_code=422, detail="No sources provided.")

    results = []
    total = 0

    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        for src in body.sources:
            name = src.service_name or src.url
            try:
                resp = await client.get(src.url)
                resp.raise_for_status()
                content = resp.content
                indexed = await _swagger_indexer.ingest(
                    content=content,
                    filename=src.url.split("/")[-1] or "swagger.json",
                    service_name=name,
                )
                total += indexed
                results.append({"url": src.url, "service": name, "indexed_chunks": indexed, "status": "ok"})
                logger.info("swagger_url_ingested", url=src.url, service=name, chunks=indexed)
            except Exception as exc:
                logger.error("swagger_url_ingest_error", url=src.url, error=str(exc))
                results.append({"url": src.url, "service": name, "status": "error", "error": str(exc)})

    return SwaggerURLBatchResponse(results=results, total_chunks=total)


@router.post(
    "/document",
    response_model=IngestResponse,
    summary="Ingest a plain-text internal document",
)
async def ingest_document(
    file: UploadFile = File(..., description="Plain text or markdown file"),
    source_name: Optional[str] = Form(None),
):
    """
    Index a plain-text document (README, runbook, ADR, etc.) into the vector DB.
    """
    from app.retrieval.vector_store import get_vector_store
    from app.retrieval.embeddings import get_embedder

    content_bytes = await file.read()
    text = content_bytes.decode("utf-8", errors="replace")
    if not text.strip():
        raise HTTPException(status_code=422, detail="File appears to be empty.")

    # Simple fixed-size chunking
    chunk_size = 512
    words = text.split()
    chunks = [
        " ".join(words[i : i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]

    embedder = get_embedder()
    vs = get_vector_store()

    points = []
    for idx, chunk in enumerate(chunks):
        vector = await embedder.embed(chunk)
        points.append({
            "id": f"{file.filename}_{idx}",
            "vector": vector,
            "payload": {
                "text": chunk,
                "source": source_name or file.filename,
                "chunk_index": idx,
            },
        })

    vs.upsert("internal_docs", points)

    logger.info("document_ingested", source=source_name, chunks=len(chunks))
    return IngestResponse(
        status="ok",
        indexed_chunks=len(chunks),
        collection="internal_docs",
    )
