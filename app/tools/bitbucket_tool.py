"""
Bitbucket Tool Suite.

Provides the following tools:
  - bitbucket_list_repos        : List repositories in the workspace
  - bitbucket_search_code       : Search across repositories by filename or content
  - bitbucket_get_file          : Retrieve a file from a repo/branch
  - bitbucket_list_pull_requests: List pull requests for a repository
  - bitbucket_get_pull_request  : Get PR detail including description and status
  - bitbucket_get_repo          : Get details of a specific repository
  - bitbucket_list_branches     : List branches of a repository
  - bitbucket_get_commits       : Get recent commits for a repo/branch
  - bitbucket_get_pr_diff       : Get the diff of a pull request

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
_MAX_COMMITS = 15   # Max commits to return
_MAX_DIFF_LINES = 200  # Max diff lines to return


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
        api_token: Optional[str] = None,
    ):
        effective_workspace = workspace  or settings.BITBUCKET_WORKSPACE
        effective_token     = api_token  or settings.BITBUCKET_API_TOKEN

        if not all([effective_workspace, effective_token]):
            missing = []
            if not effective_workspace:
                missing.append("BITBUCKET_WORKSPACE")
            if not effective_token:
                missing.append("BITBUCKET_API_TOKEN")
            raise RuntimeError(
                f"Bitbucket is not configured. Missing: {', '.join(missing)}. "
                "Generate a Bitbucket API token at "
                "https://bitbucket.org/account/settings/personal-access-tokens "
                "(scopes: Repositories Read, Pull requests Read+Write)."
            )
        self._workspace = effective_workspace
        self._http = httpx.AsyncClient(
            timeout=30,
            headers={"Authorization": f"Bearer {effective_token}"},
        )

    # ------------------------------------------------------------------
    # Repositories
    # ------------------------------------------------------------------

    async def list_repos(self, page: int = 1) -> Dict[str, Any]:
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}",
            params={
                "pagelen": _MAX_PAGE_LEN,
                "page": page,
                "fields": "values.slug,values.name,values.description,values.language,values.updated_on,values.mainbranch,values.size,next",
            },
        )
        resp.raise_for_status()
        return resp.json()

    async def get_repo(self, repo_slug: str) -> Dict[str, Any]:
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}/{repo_slug}",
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
    # Branches
    # ------------------------------------------------------------------

    async def list_branches(self, repo_slug: str, page: int = 1) -> Dict[str, Any]:
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}/{repo_slug}/refs/branches",
            params={
                "pagelen": _MAX_PAGE_LEN,
                "page": page,
                "fields": "values.name,values.target.hash,values.target.date,values.target.author.raw,next",
            },
        )
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # Commits
    # ------------------------------------------------------------------

    async def get_commits(self, repo_slug: str, branch: str = "main", page: int = 1) -> Dict[str, Any]:
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}/{repo_slug}/commits/{branch}",
            params={
                "pagelen": _MAX_COMMITS,
                "page": page,
                "fields": "values.hash,values.message,values.author.raw,values.date,values.parents.hash,next",
            },
        )
        resp.raise_for_status()
        return resp.json()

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
                "fields": "id,title,state,description,author.display_name,source.branch.name,destination.branch.name,updated_on,created_on,participants,reviewers,links",
            },
        )
        resp.raise_for_status()
        return resp.json()

    async def get_pr_diff(self, repo_slug: str, pr_id: int) -> str:
        """Return the unified diff of a PR (truncated to _MAX_DIFF_LINES lines)."""
        resp = await self._http.get(
            f"{_BB_API}/repositories/{self._workspace}/{repo_slug}/pullrequests/{pr_id}/diff",
        )
        resp.raise_for_status()
        lines = resp.text.splitlines()
        if len(lines) > _MAX_DIFF_LINES:
            return "\n".join(lines[:_MAX_DIFF_LINES]) + f"\n... [{len(lines) - _MAX_DIFF_LINES} more lines truncated]"
        return resp.text

    async def create_pull_request(
        self,
        repo_slug: str,
        title: str,
        source_branch: str,
        destination_branch: str,
        description: str = "",
        close_source_branch: bool = False,
        reviewers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Create a pull request in the given repository."""
        payload: Dict[str, Any] = {
            "title": title,
            "source": {"branch": {"name": source_branch}},
            "destination": {"branch": {"name": destination_branch}},
            "close_source_branch": close_source_branch,
        }
        if description:
            payload["description"] = description
        if reviewers:
            payload["reviewers"] = [{"uuid": r} if r.startswith("{") else {"display_name": r} for r in reviewers]

        resp = await self._http.post(
            f"{_BB_API}/repositories/{self._workspace}/{repo_slug}/pullrequests",
            json=payload,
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
        api_token=c.get("bitbucket_api_token"),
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
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            data = await client.list_repos(page=page)
            repos = [
                {
                    "slug": r.get("slug"),
                    "name": r.get("name", r.get("slug", "")),
                    "description": r.get("description", ""),
                    "language": r.get("language", ""),
                    "main_branch": (r.get("mainbranch") or {}).get("name", ""),
                    "updated_on": r.get("updated_on", "")[:10],
                }
                for r in data.get("values", [])
            ]
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"repos": repos, "has_next": bool(data.get("next"))}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("bitbucket_list_repos_error", error=str(exc))
            return _bb_error(exc, "list_repos")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: Get Repository Details
# ---------------------------------------------------------------------------

class BitbucketGetRepoTool(BaseTool):
    name = "bitbucket_get_repo"
    description = (
        "Get detailed information about a specific Bitbucket repository: "
        "description, main branch, language, size, clone URLs and more. "
        "Use when the user asks about a specific repo's details or configuration."
    )
    parameters = [
        ToolParameter("repo_slug", "Repository slug/name (e.g. 'my-service')"),
    ]

    async def run(self, repo_slug: str, _bb_ctx: Optional[Dict[str, Any]] = None, **_: Any) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            repo = await client.get_repo(repo_slug)
            clone_links = {
                link["name"]: link["href"]
                for link in repo.get("links", {}).get("clone", [])
            }
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {
                "slug": repo.get("slug"),
                "name": repo.get("name", ""),
                "full_name": repo.get("full_name", ""),
                "description": repo.get("description", ""),
                "language": repo.get("language", ""),
                "main_branch": (repo.get("mainbranch") or {}).get("name", ""),
                "is_private": repo.get("is_private", True),
                "size": repo.get("size", 0),
                "created_on": repo.get("created_on", "")[:10],
                "updated_on": repo.get("updated_on", "")[:10],
                "clone_https": clone_links.get("https", ""),
                "clone_ssh": clone_links.get("ssh", ""),
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("bitbucket_get_repo_error", error=str(exc))
            return _bb_error(exc, f"get_repo:{repo_slug}")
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
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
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
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"results": results, "total": data.get("size", len(results))}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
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
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            content = await client.get_file(repo_slug, file_path, branch)
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"repo": repo_slug, "branch": branch, "path": file_path, "content": content}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("bitbucket_get_file_error", error=str(exc))
            return _bb_error(exc, f"{repo_slug}/{file_path}")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: List Branches
# ---------------------------------------------------------------------------

class BitbucketListBranchesTool(BaseTool):
    name = "bitbucket_list_branches"
    description = (
        "List all branches of a Bitbucket repository. "
        "Use when the user asks about branches, what branches exist, or wants to know "
        "the branch structure of a repository."
    )
    parameters = [
        ToolParameter("repo_slug", "Repository slug/name (e.g. 'my-service')"),
        ToolParameter("page", "Page number (default 1)", type_="integer", required=False),
    ]

    async def run(
        self,
        repo_slug: str,
        page: int = 1,
        _bb_ctx: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            data = await client.list_branches(repo_slug, page)
            branches = [
                {
                    "name": b.get("name"),
                    "last_commit": (b.get("target") or {}).get("hash", "")[:8],
                    "last_commit_date": (b.get("target") or {}).get("date", "")[:10],
                    "author": (b.get("target") or {}).get("author", {}).get("raw", ""),
                }
                for b in data.get("values", [])
            ]
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"repo": repo_slug, "branches": branches, "has_next": bool(data.get("next"))}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("bitbucket_list_branches_error", error=str(exc))
            return _bb_error(exc, f"list_branches:{repo_slug}")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: Get Commits
# ---------------------------------------------------------------------------

class BitbucketGetCommitsTool(BaseTool):
    name = "bitbucket_get_commits"
    description = (
        "Get recent commits for a Bitbucket repository branch. "
        "Use when the user asks about recent changes, commit history, or what was deployed."
    )
    parameters = [
        ToolParameter("repo_slug", "Repository slug/name (e.g. 'my-service')"),
        ToolParameter("branch", "Branch name (default: 'main')", required=False),
        ToolParameter("page", "Page number (default 1)", type_="integer", required=False),
    ]

    async def run(
        self,
        repo_slug: str,
        branch: str = "main",
        page: int = 1,
        _bb_ctx: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            data = await client.get_commits(repo_slug, branch, page)
            commits = [
                {
                    "hash": c.get("hash", "")[:8],
                    "message": c.get("message", "").split("\n")[0][:120],  # first line only
                    "author": c.get("author", {}).get("raw", ""),
                    "date": c.get("date", "")[:10],
                }
                for c in data.get("values", [])
            ]
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"repo": repo_slug, "branch": branch, "commits": commits, "has_next": bool(data.get("next"))}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("bitbucket_get_commits_error", error=str(exc))
            return _bb_error(exc, f"get_commits:{repo_slug}@{branch}")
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
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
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
                    "updated_on": pr.get("updated_on", "")[:10],
                }
                for pr in data.get("values", [])
            ]
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"repo": repo_slug, "state": state, "pull_requests": prs, "has_next": bool(data.get("next"))}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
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
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            pr = await client.get_pull_request(repo_slug, pr_id)
            result = {
                "id": pr.get("id"),
                "title": pr.get("title"),
                "state": pr.get("state"),
                "description": (pr.get("description") or "")[:1000],
                "author": pr.get("author", {}).get("display_name"),
                "source": pr.get("source", {}).get("branch", {}).get("name"),
                "destination": pr.get("destination", {}).get("branch", {}).get("name"),
                "created_on": pr.get("created_on", "")[:10],
                "updated_on": pr.get("updated_on", "")[:10],
                "participants": [
                    {"user": p.get("user", {}).get("display_name"), "role": p.get("role"), "approved": p.get("approved", False)}
                    for p in pr.get("participants", [])
                ],
                "reviewers": [
                    {"user": r.get("display_name")}
                    for r in pr.get("reviewers", [])
                ],
            }
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return result
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("bitbucket_get_pr_error", error=str(exc))
            return _bb_error(exc, f"get_pr:{repo_slug}#{pr_id}")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: Get PR Diff
# ---------------------------------------------------------------------------

class BitbucketGetPRDiffTool(BaseTool):
    name = "bitbucket_get_pr_diff"
    description = (
        "Get the unified diff (code changes) of a specific Bitbucket pull request. "
        "Use when the user wants to review what code changed in a PR."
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
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            diff = await client.get_pr_diff(repo_slug, pr_id)
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"repo": repo_slug, "pr_id": pr_id, "diff": diff}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("bitbucket_get_pr_diff_error", error=str(exc))
            return _bb_error(exc, f"get_pr_diff:{repo_slug}#{pr_id}")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Tool: Create Pull Request
# ---------------------------------------------------------------------------

class BitbucketCreatePRTool(BaseTool):
    name = "bitbucket_create_pull_request"
    description = (
        "Create a new pull request in a Bitbucket repository. "
        "Use when the user asks to open, create or raise a PR from one branch to another. "
        "Example: 'create a PR in repo-x from dev to main'."
    )
    parameters = [
        ToolParameter("repo_slug", "Repository slug/name (e.g. 'yib-backend')"),
        ToolParameter("title", "Pull request title"),
        ToolParameter("source_branch", "Source branch (the branch with changes, e.g. 'dev', 'feature/login')"),
        ToolParameter("destination_branch", "Target branch to merge into (e.g. 'main', 'master', 'develop')"),
        ToolParameter("description", "PR description (optional, supports markdown)", required=False),
        ToolParameter(
            "close_source_branch",
            "Automatically delete the source branch after merge (default: false)",
            type_="boolean",
            required=False,
        ),
    ]

    async def run(
        self,
        repo_slug: str,
        title: str,
        source_branch: str,
        destination_branch: str,
        description: str = "",
        close_source_branch: bool = False,
        _bb_ctx: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="attempt").inc()
        client = _client_from_ctx(_bb_ctx)
        try:
            pr = await client.create_pull_request(
                repo_slug=repo_slug,
                title=title,
                source_branch=source_branch,
                destination_branch=destination_branch,
                description=description,
                close_source_branch=bool(close_source_branch),
            )
            pr_id = pr.get("id")
            pr_url = pr.get("links", {}).get("html", {}).get("href", "")
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("bitbucket_pr_created", repo=repo_slug, pr_id=pr_id, source=source_branch, dest=destination_branch)
            return {
                "created": True,
                "id": pr_id,
                "title": pr.get("title"),
                "state": pr.get("state"),
                "source_branch": source_branch,
                "destination_branch": destination_branch,
                "author": pr.get("author", {}).get("display_name", ""),
                "url": pr_url,
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("bitbucket_create_pr_error", error=str(exc))
            return _bb_error(exc, f"create_pr:{repo_slug} {source_branch}->{destination_branch}")
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Register all tools
# ---------------------------------------------------------------------------

tool_registry.register(BitbucketListReposTool())
tool_registry.register(BitbucketGetRepoTool())
tool_registry.register(BitbucketSearchCodeTool())
tool_registry.register(BitbucketGetFileTool())
tool_registry.register(BitbucketListBranchesTool())
tool_registry.register(BitbucketGetCommitsTool())
tool_registry.register(BitbucketListPRsTool())
tool_registry.register(BitbucketGetPRTool())
tool_registry.register(BitbucketGetPRDiffTool())
tool_registry.register(BitbucketCreatePRTool())
