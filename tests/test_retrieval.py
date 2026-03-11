"""Tests for the Swagger indexer chunk extraction."""

import json
import pytest

from app.retrieval.swagger_indexer import SwaggerIndexer


SAMPLE_OPENAPI = {
    "openapi": "3.0.0",
    "info": {"title": "Test API", "version": "1.0.0"},
    "paths": {
        "/users": {
            "get": {
                "summary": "List users",
                "description": "Returns a paginated list of users.",
                "tags": ["Users"],
                "parameters": [
                    {
                        "name": "limit",
                        "in": "query",
                        "required": False,
                        "description": "Max results to return",
                    }
                ],
                "responses": {"200": {"description": "OK"}},
            },
            "post": {
                "summary": "Create user",
                "description": "Creates a new user account.",
                "tags": ["Users"],
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "email": {"type": "string"},
                                },
                            }
                        }
                    }
                },
                "responses": {
                    "201": {"description": "Created"},
                    "400": {"description": "Bad Request"},
                },
            },
        },
        "/users/{id}": {
            "get": {
                "summary": "Get user by ID",
                "tags": ["Users"],
                "parameters": [
                    {"name": "id", "in": "path", "required": True, "description": "User ID"}
                ],
                "responses": {"200": {"description": "OK"}, "404": {"description": "Not found"}},
            }
        },
    },
}


class TestSwaggerIndexer:
    def setup_method(self):
        self.indexer = SwaggerIndexer()

    def test_extract_chunks_returns_all_endpoints(self):
        chunks = self.indexer._extract_chunks(SAMPLE_OPENAPI, "test-service")
        assert len(chunks) == 3  # GET /users, POST /users, GET /users/{id}

    def test_chunk_has_required_fields(self):
        chunks = self.indexer._extract_chunks(SAMPLE_OPENAPI, "test-service")
        for chunk in chunks:
            assert "method" in chunk
            assert "path" in chunk
            assert "text" in chunk
            assert "summary" in chunk

    def test_chunk_text_contains_service_name(self):
        chunks = self.indexer._extract_chunks(SAMPLE_OPENAPI, "my-api")
        for chunk in chunks:
            assert "my-api" in chunk["text"]

    def test_parse_json(self):
        content = json.dumps(SAMPLE_OPENAPI).encode()
        spec = self.indexer._parse(content, "api.json")
        assert "paths" in spec

    def test_parse_yaml(self):
        import yaml
        content = yaml.dump(SAMPLE_OPENAPI).encode()
        spec = self.indexer._parse(content, "api.yaml")
        assert "paths" in spec

    def test_empty_paths_returns_empty_chunks(self):
        spec = {"openapi": "3.0.0", "paths": {}}
        chunks = self.indexer._extract_chunks(spec, "empty")
        assert chunks == []
