"""
Jira Tool Suite.

Provides the following tools:
  - jira_search_tickets      : Full-text / JQL search
  - jira_get_ticket          : Fetch a specific ticket by key
  - jira_get_project_bugs    : All open bugs for a project
  - jira_get_assigned_tickets: Tickets assigned to a user
  - jira_list_projects       : List all accessible Jira projects
  - jira_get_sprint_tickets  : Tickets in the active/specified sprint
  - jira_get_epics           : List epics for a project
  - jira_get_project_summary : Stats and metadata for a project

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

# Hard cap on max_results to stay within token limits.
_MAX_RESULTS_CAP = 25

# Detect if the model passed raw JQL in the query field (e.g. "project = YIB").
_RAW_JQL_RE = re.compile(
    r'\b(project|issuetype|status|priority|assignee|reporter|text)\s*(=|!=|~|IN|NOT IN|>|<)\s*',
    re.IGNORECASE,
)

# Regex that detects natural language queries meaning "list/count all tickets".
_LIST_ALL_RE = re.compile(
    r"\b(todos|todas|listar|lista|mostrar|mu[eé]strame|ver todos|"
    r"recientes|[uú]ltimos|[uú]ltimas|recent|all tickets|show tickets|list tickets|"
    r"cu[aá]ntos|cantidad|total|hay|existen|cu[aá]l es el total|"
    r"how many|count|conteo|n[uú]mero de tickets|n[uú]mero de tareas)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# ADF → plain text helper
# ---------------------------------------------------------------------------

def _adf_to_text(node: Any, depth: int = 0) -> str:
    """Recursively extract plain text from an Atlassian Document Format node."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return " ".join(_adf_to_text(n, depth) for n in node)
    if not isinstance(node, dict):
        return str(node)

    node_type = node.get("type", "")
    text = node.get("text", "")
    children = node.get("content", [])

    if node_type == "text":
        return text
    if node_type in ("paragraph", "heading"):
        inner = _adf_to_text(children, depth)
        return inner + "\n"
    if node_type == "bulletList":
        lines = []
        for item in children:
            lines.append("• " + _adf_to_text(item.get("content", []), depth + 1).strip())
        return "\n".join(lines) + "\n"
    if node_type == "orderedList":
        lines = []
        for i, item in enumerate(children, 1):
            lines.append(f"{i}. " + _adf_to_text(item.get("content", []), depth + 1).strip())
        return "\n".join(lines) + "\n"
    if node_type == "listItem":
        return _adf_to_text(children, depth)
    if node_type == "codeBlock":
        code = _adf_to_text(children, depth)
        return f"```\n{code}\n```\n"
    if node_type == "blockquote":
        return "> " + _adf_to_text(children, depth).strip() + "\n"
    if node_type == "hardBreak":
        return "\n"
    if node_type == "rule":
        return "\n---\n"
    if node_type == "doc":
        return _adf_to_text(children, depth)
    # Fallback: recurse into children
    return _adf_to_text(children, depth)


def _description_to_text(description: Any) -> str:
    """Convert a Jira description field (ADF or plain string) to readable text."""
    if not description:
        return ""
    if isinstance(description, str):
        return description[:3000]
    if isinstance(description, dict):
        return _adf_to_text(description)[:3000]
    return str(description)[:3000]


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
            "fields": ",".join(fields) if fields else "summary,status,assignee,priority,issuetype",
        }
        resp = await self._http.get(f"{self._base}/rest/api/3/search/jql", params=params)
        resp.raise_for_status()
        data = resp.json()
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
            data = await self.jql_search(jql, max_results=1, fields=["summary"])
            return data.get("total", 0)

    async def get_issue(self, issue_key: str) -> Dict[str, Any]:
        resp = await self._http.get(f"{self._base}/rest/api/3/issue/{issue_key}")
        resp.raise_for_status()
        return resp.json()

    async def list_projects(self, keys: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """List accessible projects. If *keys* provided, filter to those keys."""
        projects = []
        start = 0
        page_size = 50
        while True:
            resp = await self._http.get(
                f"{self._base}/rest/api/3/project/search",
                params={"startAt": start, "maxResults": page_size, "orderBy": "key"},
            )
            resp.raise_for_status()
            data = resp.json()
            values = data.get("values", [])
            projects.extend(values)
            if data.get("isLast", True) or len(values) < page_size:
                break
            start += page_size
        if keys:
            upper_keys = {k.upper() for k in keys}
            projects = [p for p in projects if p.get("key", "").upper() in upper_keys]
        return projects

    async def get_project(self, project_key: str) -> Dict[str, Any]:
        """Get project metadata including issue types and statuses."""
        resp = await self._http.get(
            f"{self._base}/rest/api/3/project/{project_key.upper()}",
            params={"expand": "issueTypes"},
        )
        resp.raise_for_status()
        return resp.json()

    async def get_board_by_project(self, project_key: str) -> Optional[int]:
        """Find the first Scrum/Kanban board for the given project key."""
        try:
            resp = await self._http.get(
                f"{self._base}/rest/agile/1.0/board",
                params={"projectKeyOrId": project_key.upper(), "maxResults": 1},
            )
            resp.raise_for_status()
            values = resp.json().get("values", [])
            return values[0]["id"] if values else None
        except Exception:
            return None

    async def get_sprint_issues(
        self, board_id: int, sprint_state: str = "active"
    ) -> Dict[str, Any]:
        """Get issues in the active (or specified state) sprint of a board."""
        # Find the sprint
        sprint_resp = await self._http.get(
            f"{self._base}/rest/agile/1.0/board/{board_id}/sprint",
            params={"state": sprint_state, "maxResults": 1},
        )
        sprint_resp.raise_for_status()
        sprints = sprint_resp.json().get("values", [])
        if not sprints:
            return {"sprint": None, "issues": [], "total": 0}

        sprint = sprints[0]
        sprint_id = sprint["id"]

        # Get sprint issues
        issues_resp = await self._http.get(
            f"{self._base}/rest/agile/1.0/sprint/{sprint_id}/issue",
            params={"maxResults": _MAX_RESULTS_CAP, "fields": "summary,status,assignee,priority,issuetype"},
        )
        issues_resp.raise_for_status()
        data = issues_resp.json()
        return {
            "sprint_id": sprint_id,
            "sprint_name": sprint.get("name", ""),
            "sprint_state": sprint.get("state", ""),
            "sprint_start": sprint.get("startDate", ""),
            "sprint_end": sprint.get("endDate", ""),
            "issues": data.get("issues", []),
            "total": data.get("total", 0),
        }

    async def search_users(self, query: str) -> List[Dict[str, Any]]:
        """Search for Jira users by display name or email (returns accountId)."""
        resp = await self._http.get(
            f"{self._base}/rest/api/3/user/search",
            params={"query": query, "maxResults": 5},
        )
        resp.raise_for_status()
        return resp.json()

    async def create_issue(self, fields: Dict[str, Any]) -> Dict[str, Any]:
        """Create a Jira issue. *fields* is the raw Jira fields dict."""
        resp = await self._http.post(
            f"{self._base}/rest/api/3/issue",
            json={"fields": fields},
        )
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
    instead of hallucinating.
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
        ToolParameter("status", "Filter by status (e.g. 'In Progress', 'To Do', 'Done')", required=False),
    ]

    async def run(
        self,
        query: str,
        max_results: int = 10,
        project: Optional[str] = None,
        status: Optional[str] = None,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            max_results = min(int(max_results) if max_results is not None else 10, _MAX_RESULTS_CAP)
            client = _client_from_ctx(_jira_ctx)
            proj_filter = _project_filter(project, _jira_ctx)

            q = query.strip()

            if q == "*" or _LIST_ALL_RE.search(q):
                jql_parts = []
                if proj_filter:
                    jql_parts.append(proj_filter)
                if status:
                    jql_parts.append(f'status = "{status}"')
                jql = (" AND ".join(jql_parts) + " ORDER BY updated DESC") if jql_parts else "project is not EMPTY ORDER BY updated DESC"
                total = await client.count_jql(jql)
                TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
                logger.info("jira_count", query=query, total=total)
                return {
                    "total": total,
                    "issues": [],
                    "hint": "Solo se devuelve el conteo total. Para ver tickets específicos, llama de nuevo con una query más concreta.",
                }
            elif _RAW_JQL_RE.search(q):
                jql = q if " ORDER BY " in q.upper() else q + " ORDER BY updated DESC"
                if status and "status" not in q.lower():
                    jql = f'status = "{status}" AND ' + jql
            else:
                jql_parts = [f'text ~ "{q}"']
                if proj_filter:
                    jql_parts.insert(0, proj_filter)
                if status:
                    jql_parts.append(f'status = "{status}"')
                jql = " AND ".join(jql_parts) + " ORDER BY updated DESC"

            data = await client.jql_search(
                jql, max_results=max_results,
                fields=["summary", "status", "assignee", "priority", "issuetype", "created", "updated"],
            )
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
        results = []
        for issue in raw_issues:
            fields = issue.get("fields", {})
            results.append({
                "key": issue.get("key"),
                "summary": fields.get("summary", ""),
                "status": (fields.get("status") or {}).get("name", ""),
                "priority": (fields.get("priority") or {}).get("name", ""),
                "assignee": (fields.get("assignee") or {}).get("displayName", "Unassigned"),
                "type": (fields.get("issuetype") or {}).get("name", ""),
                "updated": fields.get("updated", "")[:10],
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
                "type": (fields.get("issuetype") or {}).get("name", ""),
                "status": (fields.get("status") or {}).get("name", ""),
                "priority": (fields.get("priority") or {}).get("name", ""),
                "assignee": (fields.get("assignee") or {}).get("displayName", "Unassigned"),
                "reporter": (fields.get("reporter") or {}).get("displayName", ""),
                "created": fields.get("created", ""),
                "updated": fields.get("updated", ""),
                "description": _description_to_text(fields.get("description")),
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
        ToolParameter("project", "Jira project key (e.g. BACKEND, YIB)"),
        ToolParameter("max_results", "Maximum number of bugs to return (default 20). Pass as a number.", required=False),
    ]

    async def run(
        self,
        project: str,
        max_results: int = 20,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            max_results = min(int(max_results) if max_results is not None else 20, _MAX_RESULTS_CAP)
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
        max_results: int = 15,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            max_results = min(int(max_results) if max_results is not None else 15, _MAX_RESULTS_CAP)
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
# Tool: List Projects
# ---------------------------------------------------------------------------

class JiraListProjectsTool(BaseTool):
    name = "jira_list_projects"
    description = (
        "List all accessible Jira projects. "
        "Use when the user asks what projects are available or configured, "
        "or wants an overview of all projects."
    )
    parameters = []

    async def run(self, _jira_ctx: Optional[Dict[str, Any]] = None, **_: Any) -> Dict[str, Any]:
        try:
            client = _client_from_ctx(_jira_ctx)
            configured_keys: List[str] = (_jira_ctx or {}).get("jira_projects") or []
            projects = await client.list_projects(keys=configured_keys or None)
            result = [
                {
                    "key": p.get("key"),
                    "name": p.get("name"),
                    "type": p.get("projectTypeKey", ""),
                    "style": p.get("style", ""),
                }
                for p in projects
            ]
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("jira_list_projects", count=len(result))
            return {"projects": result, "total": len(result)}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            return _jira_error(exc, "list_projects")


# ---------------------------------------------------------------------------
# Tool: Get Sprint Tickets
# ---------------------------------------------------------------------------

class JiraGetSprintTicketsTool(BaseTool):
    name = "jira_get_sprint_tickets"
    description = (
        "Retrieve tickets in the active (or specified) sprint for a project. "
        "Use when the user asks about the current sprint, sprint tickets, or sprint progress."
    )
    parameters = [
        ToolParameter("project", "Jira project key (e.g. YIB, YATT)"),
        ToolParameter(
            "sprint_state",
            "Sprint state: active, closed, or future (default: active)",
            required=False,
            enum=["active", "closed", "future"],
        ),
    ]

    async def run(
        self,
        project: str,
        sprint_state: str = "active",
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            client = _client_from_ctx(_jira_ctx)
            board_id = await client.get_board_by_project(project)
            if board_id is None:
                return {
                    "tool_status": "NOT_FOUND",
                    "message": f"No se encontró un board para el proyecto {project.upper()}. El proyecto puede no tener sprints configurados.",
                }
            data = await client.get_sprint_issues(board_id, sprint_state)
            if data.get("sprint") is None and not data.get("issues"):
                sprint_name = data.get("sprint_name")
                if not sprint_name:
                    return {
                        "tool_status": "NOT_FOUND",
                        "message": f"No hay sprint en estado '{sprint_state}' para el proyecto {project.upper()}.",
                    }
            issues = JiraSearchTicketsTool._format_issues(data.get("issues", []))
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("jira_sprint", project=project, sprint=data.get("sprint_name"), issues=len(issues))
            return {
                "project": project.upper(),
                "sprint_name": data.get("sprint_name"),
                "sprint_state": data.get("sprint_state"),
                "sprint_start": data.get("sprint_start", "")[:10],
                "sprint_end": data.get("sprint_end", "")[:10],
                "issues": issues,
                "total": data.get("total", len(issues)),
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            return _jira_error(exc, context=f"sprint: {project}")


# ---------------------------------------------------------------------------
# Tool: Get Epics
# ---------------------------------------------------------------------------

class JiraGetEpicsTool(BaseTool):
    name = "jira_get_epics"
    description = (
        "List epics for a Jira project. "
        "Use when the user asks about epics, initiatives or high-level work items."
    )
    parameters = [
        ToolParameter("project", "Jira project key (e.g. YIB, YATT)"),
        ToolParameter("max_results", "Maximum number of epics to return (default 15).", required=False),
    ]

    async def run(
        self,
        project: str,
        max_results: int = 15,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            max_results = min(int(max_results) if max_results is not None else 15, _MAX_RESULTS_CAP)
            client = _client_from_ctx(_jira_ctx)
            jql = (
                f'project = {project.upper()} '
                'AND issuetype = Epic '
                'ORDER BY updated DESC'
            )
            data = await client.jql_search(
                jql, max_results=max_results,
                fields=["summary", "status", "assignee", "priority", "issuetype", "updated"],
            )
            epics = JiraSearchTicketsTool._format_issues(data.get("issues", []))
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {"project": project.upper(), "epics": epics, "total": data.get("total", 0)}
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            return _jira_error(exc, context=f"epics: {project}")


# ---------------------------------------------------------------------------
# Tool: Get Project Summary
# ---------------------------------------------------------------------------

class JiraGetProjectSummaryTool(BaseTool):
    name = "jira_get_project_summary"
    description = (
        "Get statistics and metadata for a Jira project: "
        "total tickets, breakdown by status, issue types, and project info. "
        "Use when the user asks for an overview or summary of a project."
    )
    parameters = [
        ToolParameter("project", "Jira project key (e.g. YIB, YATT)"),
    ]

    async def run(
        self,
        project: str,
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            client = _client_from_ctx(_jira_ctx)
            p = project.upper()

            # Fetch project metadata and counts in parallel-ish via sequential awaits
            project_info = await client.get_project(p)

            # Count by common statuses
            todo_count = await client.count_jql(f'project = {p} AND status = "To Do"')
            inprogress_count = await client.count_jql(f'project = {p} AND status = "In Progress"')
            done_count = await client.count_jql(f'project = {p} AND status in (Done, Closed, Resolved)')
            bugs_count = await client.count_jql(f'project = {p} AND issuetype = Bug AND status NOT IN (Done, Closed, Resolved)')
            total_count = await client.count_jql(f'project = {p}')

            issue_types = [
                {"name": it.get("name"), "subtask": it.get("subtask", False)}
                for it in project_info.get("issueTypes", [])
                if not it.get("subtask", False)
            ]

            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            return {
                "project": p,
                "name": project_info.get("name", ""),
                "description": (project_info.get("description") or "")[:500],
                "lead": (project_info.get("lead") or {}).get("displayName", ""),
                "type": project_info.get("projectTypeKey", ""),
                "issue_types": issue_types,
                "ticket_counts": {
                    "total": total_count,
                    "to_do": todo_count,
                    "in_progress": inprogress_count,
                    "done": done_count,
                    "open_bugs": bugs_count,
                },
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            return _jira_error(exc, context=f"project summary: {project}")


# ---------------------------------------------------------------------------
# Tool: Create Ticket
# ---------------------------------------------------------------------------

def _text_to_adf(text: str) -> Dict[str, Any]:
    """Convert plain text to a minimal Atlassian Document Format (ADF) doc."""
    paragraphs = []
    for line in text.split("\n"):
        line = line.strip()
        if line:
            paragraphs.append({
                "type": "paragraph",
                "content": [{"type": "text", "text": line}],
            })
    if not paragraphs:
        paragraphs.append({
            "type": "paragraph",
            "content": [{"type": "text", "text": text}],
        })
    return {"type": "doc", "version": 1, "content": paragraphs}


class JiraCreateTicketTool(BaseTool):
    name = "jira_create_ticket"
    description = (
        "Create a new Jira ticket (issue) in a project. "
        "Use when the user asks to create, add or register a new ticket, task, story or bug. "
        "If the user does not specify an issue type, default to 'Story'."
    )
    parameters = [
        ToolParameter("project", "Jira project key where the ticket will be created (e.g. YIB, YATT)"),
        ToolParameter("summary", "Ticket title / summary (one line)"),
        ToolParameter("description", "Detailed description of the ticket", required=False),
        ToolParameter(
            "issue_type",
            "Issue type: Story, Task, Bug, Epic, Subtask (default: Story)",
            required=False,
            enum=["Story", "Task", "Bug", "Epic", "Subtask"],
        ),
        ToolParameter(
            "assignee",
            "Display name or email of the person to assign the ticket to. "
            "Leave empty to leave unassigned.",
            required=False,
        ),
        ToolParameter(
            "story_points",
            "Story points estimate (numeric, e.g. 1, 2, 3, 5, 8). "
            "Only applicable to Scrum projects.",
            type_="integer",
            required=False,
        ),
        ToolParameter(
            "priority",
            "Priority: Highest, High, Medium, Low, Lowest (default: Medium)",
            required=False,
            enum=["Highest", "High", "Medium", "Low", "Lowest"],
        ),
    ]

    async def run(
        self,
        project: str,
        summary: str,
        description: Optional[str] = None,
        issue_type: str = "Story",
        assignee: Optional[str] = None,
        story_points: Optional[int] = None,
        priority: str = "Medium",
        _jira_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            client = _client_from_ctx(_jira_ctx)
            base_url = ((_jira_ctx or {}).get("jira_base_url") or settings.JIRA_BASE_URL or "").rstrip("/")

            fields: Dict[str, Any] = {
                "project": {"key": project.upper()},
                "summary": summary,
                "issuetype": {"name": issue_type},
                "priority": {"name": priority},
            }

            if description:
                fields["description"] = _text_to_adf(description)

            # Resolve assignee name/email → accountId
            if assignee:
                try:
                    users = await client.search_users(assignee)
                    if users:
                        fields["assignee"] = {"accountId": users[0]["accountId"]}
                    else:
                        logger.warning("jira_create_ticket_assignee_not_found", assignee=assignee)
                        # Proceed without assignee rather than failing
                except Exception as user_exc:
                    logger.warning("jira_create_ticket_assignee_error", error=str(user_exc))

            # Story points: Jira Cloud uses customfield_10016.
            # We attempt with SP first; if Jira rejects the field (400) we
            # retry without it so the ticket is still created.
            sp_included = False
            if story_points is not None:
                fields["customfield_10016"] = story_points
                sp_included = True

            try:
                created = await client.create_issue(fields)
            except Exception as first_exc:
                # If the request failed and we included story points, retry
                # without them (the project may not have the SP field enabled).
                if sp_included and "400" in str(first_exc):
                    logger.warning(
                        "jira_create_ticket_sp_fallback",
                        error=str(first_exc),
                    )
                    fields.pop("customfield_10016", None)
                    sp_included = False
                    created = await client.create_issue(fields)
                else:
                    raise

            issue_key = created.get("key", "")

            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="success").inc()
            logger.info("jira_ticket_created", key=issue_key, project=project)
            return {
                "created": True,
                "key": issue_key,
                "summary": summary,
                "issue_type": issue_type,
                "project": project.upper(),
                "priority": priority,
                "url": f"{base_url}/browse/{issue_key}" if issue_key else "",
                "assignee_resolved": bool(assignee and "assignee" in fields),
                "story_points_set": sp_included,
                "story_points_requested": story_points,
                "note": None if sp_included or story_points is None else
                        "Story points no pudieron asignarse: el campo no está habilitado en este proyecto.",
            }
        except Exception as exc:
            TOOL_CALLS_TOTAL.labels(tool_name=self.name, status="error").inc()
            logger.error("jira_create_ticket_error", error=str(exc))
            return _jira_error(exc, context=f"create ticket in {project}")


# ---------------------------------------------------------------------------
# Register tools
# ---------------------------------------------------------------------------

tool_registry.register(JiraSearchTicketsTool())
tool_registry.register(JiraGetTicketTool())
tool_registry.register(JiraGetProjectBugsTool())
tool_registry.register(JiraGetAssignedTicketsTool())
tool_registry.register(JiraListProjectsTool())
tool_registry.register(JiraGetSprintTicketsTool())
tool_registry.register(JiraGetEpicsTool())
tool_registry.register(JiraGetProjectSummaryTool())
tool_registry.register(JiraCreateTicketTool())
