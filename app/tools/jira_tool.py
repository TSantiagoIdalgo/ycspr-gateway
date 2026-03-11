"""
Jira Tool Suite.

Provides the following tools:
  - jira_search_tickets   : Full-text / JQL search
  - jira_get_ticket       : Fetch a specific ticket by key
  - jira_get_project_bugs : All open bugs for a project
  - jira_get_assigned     : Tickets assigned to a user

Authentication: HTTP Basic with Jira API token
(Jira Cloud: user email + API token; Jira Server: username + password).
"""

import re
from typing import Any, Dict, List, Optional

import httpx

from app.tools.base import BaseTool, ToolParameter, tool_registry
from app.config import get_settings
from app.observability.logger import get_logger
from app.observability.metrics import TOOL_CALLS_TOTAL

settings = get_settings()
logger = get_logger(__name__)

# Hard cap on max_results to stay within Groq's free-tier token limits.
_MAX_RESULTS_CAP = 10

# Detect if the model passed raw JQL in the query field (e.g. "project = YIB").
# In that case, use the query as-is instead of wrapping it in text ~ "...".
_RAW_JQL_RE = re.compile(
    r'\b(project|issuetype|status|priority|assignee|reporter|text)\s*(=|!=|~|IN|NOT IN|>|<)\s*',
    re.IGNORECASE,
)

# Regex that detects natural language queries meaning "list/count all tickets".
# Used so Groq (or any LLM with tool-calling) can ask for a full list without
# needing to pass the magic "*" query.
_LIST_ALL_RE = re.compile(
    r"\b(todos|todas|listar|lista|mostrar|mu[eé]strame|ver todos|"
    r"recientes|[uú]ltimos|[uú]ltimas|recent|all tickets|show tickets|list tickets|"
    r"cu[aá]ntos|cantidad|total|hay|existen|cu[aá]l es el total|"
    r"how many|count|conteo|n[uú]mero de tickets|n[uú]mero de tareas)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Base Jira HTTP client
# ---------------------------------------------------------------------------

class JiraClient:
    """
    Minimal async Jira REST API v3 client.

    Credentials can be supplied explicitly (from the plugin's per-request context)
    or fall back to the global `.env` values.  This allows a single gateway
    instance to serve multiple Mattermost plugin installations with different
    Jira accounts.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        user_email: Optional[str] = None,
        api_token: Optional[str] = None,
    ):
        effective_url   = base_url   or settings.JIRA_BASE_URL
        effective_email = user_email or settings.JIRA_USER_EMAIL
        effective_token = api_token  or settings.JIRA_API_TOKEN

        if not all([effective_url, effective_email, effective_token]):
            raise RuntimeError(
                "Jira is not configured. Provide credentials in the plugin config "
                "or set JIRA_BASE_URL, JIRA_USER_EMAIL and JIRA_API_TOKEN in .env."
            )
        self._base = effective_url.rstrip("/")
        self._auth = (effective_email, effective_token)
        self._http = httpx.AsyncClient(timeout=30, auth=self._auth)

    async def jql_search(
        self, jql: str, max_results: int = 20, fields: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "jql": jql,
            "maxResults": max_results,
            "fields": ",".join(fields) if fields else "summary,status,assignee,priority",
        }
        resp = await self._http.get(f"{self._base}/rest/api/3/search/jql", params=params)
        resp.raise_for_status()
        data = resp.json()
        # The new Jira Cloud search/jql endpoint removed the `total` field.
        # Use the dedicated approximate-count endpoint (POST) to get the real total.
        if "total" not in data:
            try:
                count_resp = await self._http.post(
                    f"{self._base}/rest/api/3/search/approximate-count",
                    json={"jql": jql},
                )
                count_resp.raise_for_status()
                data["total"] = count_resp.json().get("count", len(data.get("issues", [])))
            except Exception:
                data["total"] = len(data.get("issues", []))
        return data

    async def count_jql(self, jql: str) -> int:
        """Return approximate count of issues matching *jql* (no issues fetched)."""
        try:
            resp = await self._http.post(
                f"{self._base}/rest/api/3/search/approximate-count",
                json={"jql": jql},
            )
            resp.raise_for_status()
            return resp.json().get("count", 0)
        except Exception:
            # Fallback: fetch 1 issue just to get the total
            data = await self.jql_search(jql, max_results=1, fields=["summary"])
            return data.get("total", 0)

    async def get_issue(self, issue_key: str) -> Dict[str, Any]:
        resp = await self._http.get(f"{self._base}/rest/api/3/issue/{issue_key}")
        resp.raise_for_status()
        return resp.json()

    async def close(self):
        await self._http.aclose()


def _get_client(
    base_url: Optional[str] = None,
    user_email: Optional[str] = None,
    api_token: Optional[str] = None,
) -> JiraClient:
    return JiraClient(base_url=base_url, user_email=user_email, api_token=api_token)


def _client_from_ctx(ctx: Optional[Dict[str, Any]]) -> JiraClient:
    """Build a JiraClient from per-request context (falls back to .env)."""
    c = ctx or {}
    return _get_client(
        base_url=c.get("jira_base_url"),
        user_email=c.get("jira_user_email"),
        api_token=c.get("jira_api_token"),
    )


def _project_filter(explicit: Optional[str], ctx: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    Return a JQL project clause.

    Priority:
      1. Explicit ``project`` arg passed by the LLM call.
      2. ``jira_projects`` list from the per-request context (multi-project).
      3. ``JIRA_DEFAULT_PROJECT`` from .env.
    """
    if explicit:
        return f"project = {explicit.upper()}"
    projects: List[str] = (ctx or {}).get("jira_projects") or []
    if not projects and settings.JIRA_DEFAULT_PROJECT:
        projects = [settings.JIRA_DEFAULT_PROJECT]
    if not projects:
        return None
    if len(projects) == 1:
        return f"project = {projects[0].upper()}"
    keys = ", ".join(p.upper() for p in projects)
    return f"project IN ({keys})"


def _jira_error(exc: Exception, context: str = "") -> Dict[str, Any]:
    """
    Return a structured error dict that forces the LLM to report the failure
    instead of hallucinating. The INSTRUCTION field is deliberately imperative.
    """
    msg = str(exc)
    label = f" ({context})" if context else ""
    return {
        "tool_status": "ERROR",
        "error": msg,
        "INSTRUCTION": (
            f"The Jira tool failed{label}. "
            "You MUST respond to the user ONLY with: "
            f"'No pude acceder a Jira: {msg}'. "
            "Do NOT invent any tickets, projects, keys or data."
        ),
    }


# ---------------------------------------------------------------------------
# Tool: Search Tickets
# ---------------------------------------------------------------------------

class JiraSearchTicketsTool(BaseTool):
    name = "jira_search_tickets"
    description = (
        "Search Jira tickets using a text query or JQL. "
        "Use this when the user asks about tickets, tasks, stories or issues."
    )
    parameters = [
        ToolParameter("query", "Natural language query or JQL expression to search tickets"),
        ToolParameter("max_results", "Maximum number of tickets to return (default 10). Pass as a number.", required=False),
        ToolParameter("project", "Jira project key to restrict search (e.g. BACKEND)", required=False),
    ]

    async def run(
        self,
        query: str,
        max_results: int = 10,
        project: Optional[str] = None,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            # Hard cap — never return more than _MAX_RESULTS_CAP regardless of model request
            max_results = min(int(max_results) if max_results is not None else 10, _MAX_RESULTS_CAP)
            client = _client_from_ctx(_jira_ctx)
            proj_filter = _project_filter(project, _jira_ctx)

            q = query.strip()

            if q == "*" or _LIST_ALL_RE.search(q):
                # COUNT-ONLY query — only return total, no issue list (saves ~15K tokens)
                jql = (proj_filter + " ORDER BY updated DESC") if proj_filter else "project is not EMPTY ORDER BY updated DESC"
                total = await client.count_jql(jql)
                TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
                logger.info("jira_count", query=query, total=total)
                return {
                    "total": total,
                    "issues": [],
                    "hint": "Solo se devuelve el conteo total. Para ver tickets específicos, llama de nuevo con una query más concreta.",
                }
            elif _RAW_JQL_RE.search(q):
                # Model accidentally passed raw JQL — use it directly
                jql = q if " ORDER BY " in q.upper() else q + " ORDER BY updated DESC"
            else:
                jql_parts = [f'text ~ "{q}"']
                if proj_filter:
                    jql_parts.insert(0, proj_filter)
                jql = " AND ".join(jql_parts) + " ORDER BY updated DESC"

            data = await client.jql_search(jql, max_results=max_results)
            issues = self._format_issues(data.get("issues", []))
            total = data.get("total", len(issues))
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("jira_search", query=query, results=len(issues), total=total)
            return {"issues": issues, "total": total}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("jira_search_error", error=str(exc))
            return _jira_error(exc, context=f"search: {query}")

    @staticmethod
    def _format_issues(raw_issues: List[Dict]) -> List[Dict]:
        """Compact issue format — only essential fields to stay within token limits."""
        results = []
        for issue in raw_issues:
            fields = issue.get("fields", {})
            results.append({
                "key": issue.get("key"),
                "summary": fields.get("summary", ""),
                "status": (fields.get("status") or {}).get("name", ""),
                "priority": (fields.get("priority") or {}).get("name", ""),
                "assignee": ((fields.get("assignee") or {}).get("displayName", "Unassigned")),
            })
        return results


# ---------------------------------------------------------------------------
# Tool: Get Ticket
# ---------------------------------------------------------------------------

class JiraGetTicketTool(BaseTool):
    name = "jira_get_ticket"
    description = (
        "Retrieve full details of a specific Jira ticket by its key (e.g. PROJ-123). "
        "Use when the user references a specific ticket number."
    )
    parameters = [
        ToolParameter("ticket_key", "The Jira ticket key, e.g. BACKEND-42"),
    ]

    async def run(
        self,
        ticket_key: str,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            client = _client_from_ctx(_jira_ctx)
            data = await client.get_issue(ticket_key.upper())
            fields = data.get("fields", {})
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            base_url = ((_jira_ctx or {}).get("jira_base_url") or settings.JIRA_BASE_URL or "").rstrip("/")
            return {
                "key": data.get("key"),
                "summary": fields.get("summary", ""),
                "status": (fields.get("status") or {}).get("name", ""),
                "priority": (fields.get("priority") or {}).get("name", ""),
                "assignee": ((fields.get("assignee") or {}).get("displayName", "Unassigned")),
                "reporter": ((fields.get("reporter") or {}).get("displayName", "")),
                "created": fields.get("created", ""),
                "updated": fields.get("updated", ""),
                "description": str(fields.get("description") or "")[:2000],
                "labels": fields.get("labels", []),
                "components": [c.get("name") for c in fields.get("components", [])],
                "url": f"{base_url}/browse/{data.get('key')}",
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("jira_get_ticket_error", ticket=ticket_key, error=str(exc))
            return _jira_error(exc, context=f"ticket: {ticket_key}")


# ---------------------------------------------------------------------------
# Tool: Get Project Bugs
# ---------------------------------------------------------------------------

class JiraGetProjectBugsTool(BaseTool):
    name = "jira_get_project_bugs"
    description = (
        "Retrieve all open bugs for a Jira project. "
        "Useful when the user asks about the bug count or active bugs in a project."
    )
    parameters = [
        ToolParameter("project", "Jira project key (e.g. BACKEND, FRONTEND)"),
        ToolParameter("max_results", "Maximum number of bugs to return (default 20). Pass as a number.", required=False),
    ]

    async def run(
        self,
        project: str,
        max_results: int = 10,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            max_results = min(int(max_results) if max_results is not None else 10, _MAX_RESULTS_CAP)
            client = _client_from_ctx(_jira_ctx)
            jql = (
                f'project = {project.upper()} '
                'AND issuetype = Bug '
                'AND status NOT IN (Done, Closed, Resolved) '
                'ORDER BY priority ASC, updated DESC'
            )
            data = await client.jql_search(jql, max_results=max_results)
            issues = JiraSearchTicketsTool._format_issues(data.get("issues", []))
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"project": project.upper(), "open_bugs": issues, "total": data.get("total", 0)}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            return _jira_error(exc, context=f"bugs in project: {project}")


# ---------------------------------------------------------------------------
# Tool: Get Assigned Tickets
# ---------------------------------------------------------------------------

class JiraGetAssignedTicketsTool(BaseTool):
    name = "jira_get_assigned_tickets"
    description = (
        "Retrieve tickets assigned to a specific user or the current user. "
        "Use when the user asks 'what are my tickets' or 'what is assigned to X'."
    )
    parameters = [
        ToolParameter("assignee", "Jira username or email. Use 'currentUser()' for the current user.", required=False),
        ToolParameter("project", "Restrict to a project key (optional)", required=False),
        ToolParameter("max_results", "Maximum results (default 15). Pass as a number.", required=False),
    ]

    async def run(
        self,
        assignee: str = "currentUser()",
        project: Optional[str] = None,
        max_results: int = 10,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            max_results = min(int(max_results) if max_results is not None else 10, _MAX_RESULTS_CAP)
            client = _client_from_ctx(_jira_ctx)
            jql_parts = [
                f'assignee = {assignee}',
                'status NOT IN (Done, Closed)',
            ]
            proj_filter = _project_filter(project, _jira_ctx)
            if proj_filter:
                jql_parts.insert(0, proj_filter)
            jql = " AND ".join(jql_parts) + " ORDER BY updated DESC"

            data = await client.jql_search(jql, max_results=max_results)
            issues = JiraSearchTicketsTool._format_issues(data.get("issues", []))
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"assignee": assignee, "tickets": issues, "total": data.get("total", 0)}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            return _jira_error(exc, context=f"assigned to: {assignee}")


# ---------------------------------------------------------------------------
# Register tools
# ---------------------------------------------------------------------------

tool_registry.register(JiraSearchTicketsTool())
tool_registry.register(JiraGetTicketTool())
tool_registry.register(JiraGetProjectBugsTool())
tool_registry.register(JiraGetAssignedTicketsTool())
