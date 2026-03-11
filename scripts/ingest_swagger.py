#!/usr/bin/env python3
"""
CLI script to ingest Swagger/OpenAPI specs into the AI Gateway vector store.

Usage:
    # From a local file
    python scripts/ingest_swagger.py \
        --file path/to/openapi.yaml \
        --service my-service \
        --gateway-url http://localhost:8000 \
        --api-key your-api-key

    # From a remote URL
    python scripts/ingest_swagger.py \
        --url https://api.example.com/swagger.json \
        --service my-service \
        --gateway-url http://localhost:8000 \
        --api-key your-api-key

    # From an entire directory
    python scripts/ingest_swagger.py \
        --dir path/to/specs/ \
        --gateway-url http://localhost:8000 \
        --api-key your-api-key
"""

import argparse
import sys
import io
from pathlib import Path

import httpx


def ingest_file(
    file_path: Path,
    service_name: str,
    gateway_url: str,
    api_key: str,
) -> bool:
    url = f"{gateway_url.rstrip('/')}/ingest/swagger"
    headers = {"Authorization": f"Bearer {api_key}"}

    with file_path.open("rb") as f:
        try:
            response = httpx.post(
                url,
                headers=headers,
                files={"file": (file_path.name, f, "application/octet-stream")},
                data={"service_name": service_name},
                timeout=600,
            )
            response.raise_for_status()
            data = response.json()
            print(
                f"  ✓ {file_path.name} → "
                f"{data.get('indexed_chunks', '?')} chunks indexed "
                f"into '{data.get('collection', '?')}'"
            )
            return True
        except httpx.HTTPStatusError as exc:
            print(f"  ✗ {file_path.name} → HTTP {exc.response.status_code}: {exc.response.text}")
            return False
        except Exception as exc:
            print(f"  ✗ {file_path.name} → Error: {exc}")
            return False


def ingest_from_url(
    spec_url: str,
    service_name: str,
    gateway_url: str,
    api_key: str,
) -> bool:
    """Download a Swagger/OpenAPI spec from a URL and ingest it into the gateway."""
    print(f"  Descargando spec desde: {spec_url}")
    try:
        download = httpx.get(spec_url, timeout=30, follow_redirects=True)
        download.raise_for_status()
    except httpx.HTTPError as exc:
        print(f"  ✗ No se pudo descargar la spec: {exc}")
        return False

    filename = spec_url.rstrip("/").split("/")[-1] or "swagger.json"
    content = download.content

    ingest_url = f"{gateway_url.rstrip('/')}/ingest/swagger"
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        response = httpx.post(
            ingest_url,
            headers=headers,
            files={"file": (filename, io.BytesIO(content), "application/octet-stream")},
            data={"service_name": service_name},
            timeout=600,   # embedding 80+ endpoints puede tardar varios minutos en CPU
        )
        response.raise_for_status()
        data = response.json()
        print(
            f"  ✓ {service_name} ({filename}) → "
            f"{data.get('indexed_chunks', '?')} chunks indexados "
            f"en '{data.get('collection', '?')}'"
        )
        return True
    except httpx.HTTPStatusError as exc:
        print(f"  ✗ HTTP {exc.response.status_code}: {exc.response.text}")
        return False
    except Exception as exc:
        print(f"  ✗ Error: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest OpenAPI specs into the AI Gateway")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="Single OpenAPI JSON/YAML file")
    source.add_argument("--dir",  type=Path, help="Directory containing OpenAPI files")
    source.add_argument("--url",  type=str,  help="Remote URL of an OpenAPI JSON/YAML spec")
    parser.add_argument("--service", default=None, help="Service name (default: filename/URL basename)")
    parser.add_argument("--gateway-url", default="http://localhost:8000", help="AI Gateway base URL")
    parser.add_argument("--api-key",     default="change-me-in-production", help="Gateway API key")
    args = parser.parse_args()

    print(f"Gateway: {args.gateway_url}\n")

    # ---- URL ----
    if args.url:
        service = args.service or args.url.rstrip("/").split("/")[-2]
        print(f"Ingesting 1 URL …\n")
        ok = ingest_from_url(args.url, service, args.gateway_url, args.api_key)
        print(f"\nDone: {'1 succeeded' if ok else '1 failed'}.")
        sys.exit(0 if ok else 1)

    # ---- File ----
    files: list[tuple[Path, str]] = []
    if args.file:
        if not args.file.exists():
            print(f"Error: file not found: {args.file}")
            sys.exit(1)
        files.append((args.file, args.service or args.file.stem))
    else:
        if not args.dir.is_dir():
            print(f"Error: directory not found: {args.dir}")
            sys.exit(1)
        for ext in ("*.json", "*.yaml", "*.yml"):
            for p in sorted(args.dir.glob(ext)):
                files.append((p, args.service or p.stem))

    if not files:
        print("No OpenAPI files found.")
        sys.exit(0)

    print(f"Ingesting {len(files)} file(s) …\n")
    success = sum(1 for f, s in files if ingest_file(f, s, args.gateway_url, args.api_key))
    failed = len(files) - success
    print(f"\nDone: {success} succeeded, {failed} failed.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
