"""
Bitbucket Tool Suite.

Provides the following tools:
  - bitbucket_list_repos        : List repositories in the workspace
  - bitbucket_search_code       : Search across repositories by filename or content
  - bitbucket_get_file          : Retrieve a file from a repo/branch
  - bitbucket_list_pull_requests: List pull requests for a repository
  - bitbucket_get_pull_request  : Get PR detail including description and status

Authentication: HTTP Basic with Atlassian API Token
(Same email + API token used for Jira Cloud — Atlassian unified auth).
Only the workspace slug is Bitbucket-specific.
"""

from typing import Any, Dict, List, Optional

import httpx

from app.tools.base import BaseTool, ToolParameter, tool_registry
from app.config import get_settings
from app.observability.logger import get_logger
from app.observability.metrics import TOOL_CALLS_TOTAL

settings = get_settings()
logger = get_logger(__name__)

_BB_API = "https://api.bitbucket.org/2.0"
_MAX_PAGE_LEN = 25  # Keep responses small to minimise token usage


# ---------------------------------------------------------------------------
# Base Bitbucket HTTP client
# ---------------------------------------------------------------------------

class BitbucketClient:
    """
    Minimal async Bitbucket REST API 2.0 client.

    Uses the same Atlassian credentials as Jira (email + API token).
    Only the workspace slug is Bitbucket-specific.
    """

    def __init__(
        self,
        workspace: Optional[str] = None,
        user_email: Optional[str] = None,
        api_token: Optional[str] = None,
    ):
        effective_workspace = workspace  or settings.BITBUCKET_WORKSPACE
        effective_email     = user_email or settings.JIRA_USER_EMAIL
        effective_token     = api_token  or settings.JIRA_API_TOKEN

        if not all([effective_workspace, effective_email, effective_token]):
            raise RuntimeError(
                "Bitbucket is not configured. Set BITBUCKET_WORKSPACE in .env and ensure "
                "JIRA_USER_EMAIL and JIRA_API_TOKEN are set (same Atlassian credentials)."
            )
        self._workspace = effective_workspace
        self._http = httpx.AsyncClient(
            timeout=30,
            auth=(effective_email, effective_token),
        )

    # ------------------------------------------------------------------
    # Repositories
    # ------------------------------------------------------------------

    async def list_repos(self, page: int = 1) -> Dict[str, Any]:
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}",
            params={"pagelen": _MAX_PAGE_LEN, "page": page, "fields": "values.slug,values.description,values.language,values.updated_on,next"},
        )
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # Code search
    # ------------------------------------------------------------------

    async def search_code(self, query: str) -> Dict[str, Any]:
        resp = await self._http.get(
            f"{_BB_API}/workspaces/{self._workspace}/search/code",
            params={"search_query": query, "pagelen": _MAX_PAGE_LEN},
        )
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    async def get_file(self, repo_slug: str, file_path: str, branch: str = "main") -> str:
        """Return file content as a string (truncated to ~200 lines)."""
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}/{repo_slug}/src/{branch}/{file_path}",
        )
        resp.raise_for_status()
        content = resp.text
        lines = content.splitlines()
        if len(lines) > 200:
            return "\n".join(lines[:200]) + f"\n... [{len(lines) - 200} more lines truncated]"
        return content

    # ------------------------------------------------------------------
    # Pull Requests
    # ------------------------------------------------------------------

    async def list_pull_requests(
        self,
        repo_slug: str,
        state: str = "OPEN",
        page: int = 1,
    ) -> Dict[str, Any]:
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}/{repo_slug}/pullrequests",
            params={
                "state": state.upper(),
                "pagelen": _MAX_PAGE_LEN,
                "page": page,
                "fields": "values.id,values.title,values.state,values.author.display_name,values.source.branch.name,values.destination.branch.name,values.updated_on,next",
            },
        )
        resp.raise_for_status()
        return resp.json()

    async def get_pull_request(self, repo_slug: str, pr_id: int) -> Dict[str, Any]:
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}/{repo_slug}/pullrequests/{pr_id}",
            params={
                "fields": "id,title,state,description,author.display_name,source.branch.name,destination.branch.name,updated_on,participants",
            },
        )
        resp.raise_for_status()
        return resp.json()

    async def close(self):
        await self._http.aclose()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _client_from_ctx(ctx: Optional[Dict[str, Any]]) -> BitbucketClient:
    """Build a BitbucketClient from per-request context (falls back to .env)."""
    c = ctx or {}
    return BitbucketClient(
        workspace=c.get("bitbucket_workspace"),
        user_email=c.get("jira_user_email"),
        api_token=c.get("jira_api_token"),
    )


def _bb_error(exc: Exception, context: str = "") -> Dict[str, Any]:
    msg = str(exc)
    label = f" ({context})" if context else ""
    return {
        "tool_status": "ERROR",
        "error": msg,
        "INSTRUCTION": (
            f"The Bitbucket tool failed{label}. "
            "You MUST respond to the user ONLY with: "
            f"'No pude acceder a Bitbucket: {msg}'. "
            "Do NOT invent any repository names, file paths, PR IDs or any data."
        ),
    }


# ---------------------------------------------------------------------------
# Tool: List Repositories
# ---------------------------------------------------------------------------

class BitbucketListReposTool(BaseTool):
    name = "bitbucket_list_repos"
    description = (
        "List repositories in the Bitbucket workspace. "
        "Use this when the user asks about available repositories, projects or codebases."
    )
    parameters = [
        ToolParameter("page", "Page number (default 1)", type_="integer", required=False),
    ]

    async def run(self, page: int = 1, _bb_ctx: Optional[Dict[str, Any]] = None, **_: Any) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            data = await client.list_repos(page=page)
            repos = [
                {
                    "slug": r.get("slug"),
                    "description": r.get("description", ""),
                    "language": r.get("language", ""),
                    "updated_on": r.get("updated_on", ""),
                }
                for r in data.get("values", [])
            ]
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="success").inc()
            return {"repos": repos, "has_next": bool(data.get("next"))}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="error").inc()
            logger.error("bitbucket_list_repos_error", error=str(exc))
            return _bb_error(exc, "list_repos")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: Search Code
# ---------------------------------------------------------------------------

class BitbucketSearchCodeTool(BaseTool):
    name = "bitbucket_search_code"
    description = (
        "Search for code across all Bitbucket repositories in the workspace. "
        "Use this when the user asks to find a function, class, file name, or code pattern."
    )
    parameters = [
        ToolParameter("query", "Search query (filename, function name, code snippet, etc.)"),
    ]

    async def run(self, query: str, _bb_ctx: Optional[Dict[str, Any]] = None, **_: Any) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            data = await client.search_code(query)
            results = [
                {
                    "file": r.get("file", {}).get("path"),
                    "repo": r.get("file", {}).get("commit", {}).get("repository", {}).get("slug"),
                    "lines": [
                        seg.get("text") for seg in r.get("content_matches", [{}])[0].get("lines", [])
                        if seg.get("line_number")
                    ][:5],
                }
                for r in data.get("values", [])
            ]
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="success").inc()
            return {"results": results, "total": data.get("size", len(results))}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="error").inc()
            logger.error("bitbucket_search_code_error", error=str(exc))
            return _bb_error(exc, "search_code")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: Get File
# ---------------------------------------------------------------------------

class BitbucketGetFileTool(BaseTool):
    name = "bitbucket_get_file"
    description = (
        "Retrieve the contents of a specific file from a Bitbucket repository. "
        "Use this when the user asks to read, explain or review a specific file."
    )
    parameters = [
        ToolParameter("repo_slug", "Repository slug/name (e.g. 'my-service')"),
        ToolParameter("file_path", "Path to the file within the repo (e.g. 'src/main.py')"),
        ToolParameter("branch", "Branch name (default: 'main')", required=False),
    ]

    async def run(
        self,
        repo_slug: str,
        file_path: str,
        branch: str = "main",
        _bb_ctx: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            content = await client.get_file(repo_slug, file_path, branch)
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="success").inc()
            return {"repo": repo_slug, "branch": branch, "path": file_path, "content": content}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="error").inc()
            logger.error("bitbucket_get_file_error", error=str(exc))
            return _bb_error(exc, f"{repo_slug}/{file_path}")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: List Pull Requests
# ---------------------------------------------------------------------------

class BitbucketListPRsTool(BaseTool):
    name = "bitbucket_list_pull_requests"
    description = (
        "List pull requests for a Bitbucket repository. "
        "Use this when the user asks about open/merged PRs, code reviews, or pending changes."
    )
    parameters = [
        ToolParameter("repo_slug", "Repository slug/name (e.g. 'my-service')"),
        ToolParameter(
            "state",
            "PR state filter: OPEN, MERGED, DECLINED, SUPERSEDED (default: OPEN)",
            required=False,
            enum=["OPEN", "MERGED", "DECLINED", "SUPERSEDED"],
        ),
    ]

    async def run(
        self,
        repo_slug: str,
        state: str = "OPEN",
        _bb_ctx: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            data = await client.list_pull_requests(repo_slug, state)
            prs = [
                {
                    "id": pr.get("id"),
                    "title": pr.get("title"),
                    "state": pr.get("state"),
                    "author": pr.get("author", {}).get("display_name"),
                    "source": pr.get("source", {}).get("branch", {}).get("name"),
                    "destination": pr.get("destination", {}).get("branch", {}).get("name"),
                    "updated_on": pr.get("updated_on"),
                }
                for pr in data.get("values", [])
            ]
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="success").inc()
            return {"repo": repo_slug, "state": state, "pull_requests": prs, "has_next": bool(data.get("next"))}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="error").inc()
            logger.error("bitbucket_list_prs_error", error=str(exc))
            return _bb_error(exc, f"list_prs:{repo_slug}")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: Get Pull Request
# ---------------------------------------------------------------------------

class BitbucketGetPRTool(BaseTool):
    name = "bitbucket_get_pull_request"
    description = (
        "Get the full details of a specific Bitbucket pull request including title, "
        "description, status and participants. "
        "Use this when the user asks about a specific PR by ID."
    )
    parameters = [
        ToolParameter("repo_slug", "Repository slug/name (e.g. 'my-service')"),
        ToolParameter("pr_id", "Pull request ID (numeric)", type_="integer"),
    ]

    async def run(
        self,
        repo_slug: str,
        pr_id: int,
        _bb_ctx: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            pr = await client.get_pull_request(repo_slug, pr_id)
            result = {
                "id": pr.get("id"),
                "title": pr.get("title"),
                "state": pr.get("state"),
                "description": (pr.get("description") or "")[:1000],  # cap to save tokens
                "author": pr.get("author", {}).get("display_name"),
                "source": pr.get("source", {}).get("branch", {}).get("name"),
                "destination": pr.get("destination", {}).get("branch", {}).get("name"),
                "updated_on": pr.get("updated_on"),
                "participants": [
                    {"user": p.get("user", {}).get("display_name"), "role": p.get("role")}
                    for p in pr.get("participants", [])
                ],
            }
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="success").inc()
            return result
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool=self.name, status="error").inc()
            logger.error("bitbucket_get_pr_error", error=str(exc))
            return _bb_error(exc, f"get_pr:{repo_slug}#{pr_id}")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Register all tools
# ---------------------------------------------------------------------------

tool_registry.register(BitbucketListReposTool())
tool_registry.register(BitbucketSearchCodeTool())
tool_registry.register(BitbucketGetFileTool())
tool_registry.register(BitbucketListPRsTool())
tool_registry.register(BitbucketGetPRTool())
