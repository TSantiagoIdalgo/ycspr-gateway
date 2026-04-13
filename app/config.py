"""
Configuration management for AI Gateway.
All settings are read from environment variables with safe defaults.
"""

from functools import lru_cache
from typing import List, Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------
    APP_NAME: str = "AI Gateway"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # -------------------------------------------------------------------------
    # API Security
    # -------------------------------------------------------------------------
    API_KEY: str = "change-me-in-production"          # Bearer token for the gateway
    ALLOWED_HOSTS: List[str] = ["*"]

    # -------------------------------------------------------------------------
    # LLM provider (OpenAI)
    # -------------------------------------------------------------------------
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"                  # fast + cheap, supports tool-calling

    # -------------------------------------------------------------------------
    # Vector database  (Qdrant)
    # -------------------------------------------------------------------------
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION_SWAGGER: str = "swagger_endpoints"
    QDRANT_COLLECTION_DOCS: str = "internal_docs"

    # -------------------------------------------------------------------------
    # Embeddings  (OpenAI text-embedding-3-small)
    # -------------------------------------------------------------------------
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIM: int = 768                           # Must match Qdrant collection dimension

    # -------------------------------------------------------------------------
    # Jira
    # -------------------------------------------------------------------------
    JIRA_BASE_URL: Optional[str] = None               # e.g. https://company.atlassian.net
    JIRA_USER_EMAIL: Optional[str] = None
    JIRA_API_TOKEN: Optional[str] = None
    JIRA_DEFAULT_PROJECT: Optional[str] = None

    # -------------------------------------------------------------------------
    # Bitbucket
    # -------------------------------------------------------------------------
    BITBUCKET_WORKSPACE: Optional[str] = None          # e.g. devycs (bitbucket.org/{workspace}/)
    BITBUCKET_API_TOKEN: Optional[str] = None          # Bitbucket API token (Bearer).
    # NOTE: Bitbucket Cloud uses its OWN API tokens, separate from the Atlassian
    # API token used for Jira. Generate one at:
    # https://bitbucket.org/account/settings/personal-access-tokens
    # Required scopes: Repositories (Read), Pull requests (Read, Write)

    # -------------------------------------------------------------------------
    # Router / classifier
    # -------------------------------------------------------------------------
    # Keywords that force routing to the LOCAL LLM
    INTERNAL_KEYWORDS: List[str] = [
        # Jira / project tracking
        "jira", "ticket", "bug", "sprint", "backlog", "historia", "story",
        "tarea", "issue", "yib", "yatt", "patt", "kio",
        "crear ticket", "crea un ticket", "nuevo ticket", "abrir ticket", "create ticket",
        "crear tarea", "registrar bug", "crear historia",
        "epic", "epica", "épica", "iniciativa",
        "sprint activo", "sprint actual", "sprint corriente",
        "resumen del proyecto", "estadísticas del proyecto",
        # API / docs
        "swagger", "openapi", "endpoint", "api", "postman",
        "ruta", "rutas", "route", "routes",
        "base url", "base_url", "host del api",
        "parámetros del endpoint", "request body", "response schema",
        # Code / repos
        "bitbucket", "git", "repo", "repositorio", "repository",
        "branch", "branches", "rama", "ramas",
        "pull request", "pr", "merge request",
        "crear pr", "crea un pr", "abrir pr", "create pr", "open pr",
        "commit", "commits", "diff", "cambios del pr",
        # CI/CD / infra
        "pipeline", "deploy", "deployment", "ci/cd", "jenkins", "github actions",
        "kubernetes", "k8s", "docker", "infra", "infrastructure",
        "production", "staging", "ambiente", "build", "ci",
        # Docs / internal knowledge
        "confluence", "docs", "documentation", "documentacion", "wiki",
        "manual", "runbook",
        # Monitoring
        "monitoring", "alert", "grafana", "prometheus", "datadog",
        # DB
        "database", "db", "schema", "migration", "tabla", "query",
        # General internal
        "microservice", "servicio", "service", "architecture",
        "internal", "nuestro", "nuestra", "nuestra empresa", "company",
    ]

    # -------------------------------------------------------------------------
    # Security / content filter
    # -------------------------------------------------------------------------
    ENABLE_CONTENT_FILTER: bool = True
    # Patterns that must NEVER leave to external providers
    SENSITIVE_PATTERNS: List[str] = [
        r"\b(?:password|passwd|secret|api[_\s]?key|token|credential)\s*[:=]\s*\S+",
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b",               # internal IPs
    ]

    # -------------------------------------------------------------------------
    # Observability
    # -------------------------------------------------------------------------
    ENABLE_PROMETHEUS: bool = True
    PROMETHEUS_PORT: int = 9090

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",   # ignore unknown env vars (e.g. GROQ_*, ANTHROPIC_* leftovers)
    }


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton of the application settings."""
    return Settings()
