"""
LLM Orchestrator.

Central execution engine that:
  1. Builds the context (RAG retrieval).
  2. Decides which LLM client to use based on the RouteDecision.
  3. Runs the tool-calling loop (ReAct pattern).
  4. Returns a structured OrchestratorResult.

Tool-calling flow:
  ┌─────────────────────────────────────────────────────────┐
  │  while LLM wants to call a tool (finish_reason=tool_use)│
  │      1. Parse tool_call from LLM response               │
  │      2. Look up tool in registry                        │
  │      3. Execute tool                                    │
  │      4. Append tool result to message history           │
  │      5. Call LLM again with updated history             │
  └─────────────────────────────────────────────────────────┘
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.llm.base import LLMMessage
from app.llm.external_llm import get_openai_client
from app.retrieval.retriever import RAGRetriever
from app.tools.base import tool_registry
# Register all tools by importing them
import app.tools.jira_tool        # noqa: F401
import app.tools.swagger_tool     # noqa: F401
import app.tools.bitbucket_tool   # noqa: F401
from app.router.intent_classifier import RouteDecision
from app.security.content_filter import check_for_sensitive_content, ContentFilterViolation
from app.config import get_settings
from app.observability.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

_retriever = RAGRetriever()

MAX_TOOL_ITERATIONS = 5  # Safety limit for tool-call loops

# Keys that carry per-request credentials — never serialised into the system prompt.
# jira_projects is intentionally excluded: project keys (e.g. ["YIB", "YATT"])
# are not sensitive and must be visible to the model.
_SENSITIVE_CONTEXT_KEYS = {
    "openai_api_key",
    "jira_base_url",
    "jira_user_email",
    "jira_api_token",
    "swagger_services",
    "provider",
    "bitbucket_workspace",
    }


def _extract_jira_ctx(extra_context: Dict[str, Any]) -> Dict[str, Any]:
    """Return only the Jira credential/project keys from extra_context."""
    return {
        "jira_base_url":   extra_context.get("jira_base_url"),
        "jira_user_email": extra_context.get("jira_user_email"),
        "jira_api_token":  extra_context.get("jira_api_token"),
        "jira_projects":   extra_context.get("jira_projects"),
    }


def _extract_bb_ctx(extra_context: Dict[str, Any]) -> Dict[str, Any]:
    """Return Bitbucket context: workspace slug + reuse Jira Atlassian credentials."""
    return {
        "bitbucket_workspace": extra_context.get("bitbucket_workspace"),
        "jira_user_email":     extra_context.get("jira_user_email"),
        "jira_api_token":      extra_context.get("jira_api_token"),
    }

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorResult:
    answer: str
    source: str
    tools_used: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class LLMOrchestrator:
    """Routes messages to OpenAI with RAG context and tool-calling."""

    async def run(
        self,
        user: str,
        message: str,
        decision: RouteDecision,
        extra_context: Dict[str, Any],
    ) -> OrchestratorResult:
        if not (extra_context.get("openai_api_key") or settings.OPENAI_API_KEY):
            return OrchestratorResult(
                answer="No AI provider configured. Set OPENAI_API_KEY on the gateway.",
                source="none",
            )
        return await self._run_openai(user, message, extra_context)

    async def _run_openai(
        self, user: str, message: str, extra_context: Dict[str, Any]
    ) -> OrchestratorResult:
        """Call OpenAI with RAG context and native tool-calling."""
        try:
            check_for_sensitive_content(message)
        except ContentFilterViolation as exc:
            logger.warning("content_filter_block", reason=str(exc))
            return OrchestratorResult(
                answer="No puedo procesar esa solicitud: contiene información sensible.",
                source="content_filter",
            )

        jira_ctx = _extract_jira_ctx(extra_context)
        bb_ctx   = _extract_bb_ctx(extra_context)
        openai_key = extra_context.get("openai_api_key")
        jira_projects: List[str] = extra_context.get("jira_projects") or []
        bitbucket_workspace: str = extra_context.get("bitbucket_workspace") or ""

        client = get_openai_client(api_key=openai_key)

        # RAG pre-fetch: fast local vector search, no LLM tokens consumed here.
        rag_context = await _retriever.retrieve(message)
        system_prompt = _build_system_prompt(rag_context, jira_projects, bitbucket_workspace)
        messages: List[LLMMessage] = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=message),
        ]

        tools = tool_registry.all_schemas()
        tools_used: List[str] = []

        for iteration in range(MAX_TOOL_ITERATIONS):
            response = await client.chat(messages=messages, tools=tools)

            if not response.tool_calls:
                logger.info("orchestrator_done", iterations=iteration + 1)
                return OrchestratorResult(
                    answer=response.content,
                    source="openai",
                    tools_used=tools_used,
                )

            # Include tool_calls in assistant message — required for OpenAI multi-turn.
            messages.append(LLMMessage(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls,
            ))

            for tc in response.tool_calls:
                tool_result = await self._execute_tool(tc["name"], tc["arguments"], jira_ctx=jira_ctx, bb_ctx=bb_ctx)
                tools_used.append(tc["name"])
                messages.append(LLMMessage(
                    role="tool",
                    content=json.dumps(tool_result, ensure_ascii=False),
                    tool_call_id=tc["id"],
                    name=tc["name"],
                ))

        # Hit iteration limit — get final answer without offering more tools.
        final = await client.chat(messages=messages, tools=[])
        return OrchestratorResult(
            answer=final.content,
            source="openai",
            tools_used=tools_used,
        )

    # ------------------------------------------------------------------
    # Tool execution helper
    # ------------------------------------------------------------------

    @staticmethod
    async def _execute_tool(
        name: str,
        args: Dict[str, Any],
        jira_ctx: Optional[Dict[str, Any]] = None,
        bb_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        tool = tool_registry.get(name)
        if tool is None:
            logger.warning("unknown_tool", name=name)
            return {"error": f"Tool '{name}' not found."}
        try:
            call_args = dict(args)
            if name.startswith("jira_") and jira_ctx:
                call_args["_jira_ctx"] = jira_ctx
            if name.startswith("bitbucket_") and bb_ctx:
                call_args["_bb_ctx"] = bb_ctx
            result = await tool.run(**call_args)
            logger.info("tool_executed", tool=name)
            return result
        except Exception as exc:
            logger.error("tool_execution_error", tool=name, error=str(exc))
            return {"error": str(exc)}

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_system_prompt(
    rag_context: Any,
    jira_projects: List[str],
    bitbucket_workspace: str = "",
) -> str:
    projects_block = ""
    if jira_projects:
        keys = ", ".join(jira_projects)
        projects_block = (
            f"\n\n## Configured Jira Projects\n"
            f"Projects available: **{keys}**\n"
            f"Omit the `project` parameter to search all projects. "
            f"Set `project` only when the user asks about a specific one."
        )

    bb_block = ""
    if bitbucket_workspace:
        bb_block = f"\n\n## Bitbucket Workspace\nWorkspace: **{bitbucket_workspace}**"

    rag_block = ""
    if rag_context:
        rag_block = f"\n\n## Retrieved Context\n{rag_context}"

    return _SYSTEM_PROMPT + projects_block + bb_block + rag_block


_SYSTEM_PROMPT = """\
You are an internal AI assistant for a software engineering company.
Reply in the SAME language as the user (Spanish if they write in Spanish).

## Rules
1. For Jira questions (tickets, tasks, bugs, sprints, epics, projects): ALWAYS call a Jira tool first. Never answer from memory.
2. For Bitbucket questions (repos, branches, commits, PRs, code): ALWAYS call a Bitbucket tool first.
3. For API/endpoint questions: call swagger_search_endpoints, swagger_list_endpoints or swagger_get_endpoint.
4. NEVER invent ticket keys, endpoint paths, repo names, assignees, or any data.
5. If a tool returns an error, report it exactly to the user.
6. Be concise. Use Markdown.
7. When creating a Jira ticket or Bitbucket PR, confirm the result to the user showing the key/ID and URL.

## Jira Tool Guide
- **jira_list_projects**: When user asks what projects are available or configured.
- **jira_search_tickets**: Natural language query. Use `project` for project-specific queries, `status` for filtering by status.
  To count tickets: query="*", project="<KEY>". Default max_results=10, max 25.
- **jira_get_ticket**: For specific ticket keys like YIB-123. Returns full description (ADF converted to plain text).
- **jira_get_project_bugs**: All open bugs in a project, sorted by priority.
- **jira_get_assigned_tickets**: Tickets assigned to a user. Use assignee="currentUser()" for current user.
- **jira_get_sprint_tickets**: Tickets in the active (or specified) sprint of a project. Requires board.
- **jira_get_epics**: List epics for a project.
- **jira_get_project_summary**: Project stats: total tickets, by status (To Do / In Progress / Done), open bugs, issue types, lead.
- **jira_create_ticket**: Create a new Jira ticket. Required: project, summary. Optional: description, issue_type (Story/Task/Bug/Epic), assignee (display name or email), story_points (integer), priority.
  After creation, show the ticket key and URL to the user.

## Swagger / API Tool Guide
- **swagger_list_services**: List all indexed APIs (service names and endpoint counts). Use first to discover service names.
- **swagger_search_endpoints**: Semantic search for endpoints matching a description (top 10 results).
- **swagger_list_endpoints**: List ALL endpoints of a specific service without similarity filter. Use for complete route listing.
- **swagger_get_endpoint**: Get exact parameter/response details of one endpoint by service+method+path.
  Example: service="YATT", method="POST", path="/api/orders"

## Bitbucket Tool Guide
- **bitbucket_list_repos**: List all repositories in the workspace.
- **bitbucket_get_repo**: Details of a specific repo (main branch, language, clone URLs, size).
- **bitbucket_search_code**: Search code across all repos by filename or content pattern.
- **bitbucket_get_file**: Read a specific file from a repo/branch (truncated to 200 lines).
- **bitbucket_list_branches**: List all branches of a repository.
- **bitbucket_get_commits**: Recent commits for a repo/branch (default: main, last 15 commits).
- **bitbucket_list_pull_requests**: List PRs for a repo (filter by state: OPEN/MERGED/DECLINED/SUPERSEDED).
- **bitbucket_get_pull_request**: Full PR details: description, participants, reviewers, approval status.
- **bitbucket_get_pr_diff**: Unified diff of a PR (truncated to 200 lines).
- **bitbucket_create_pull_request**: Create a new PR. Required: repo_slug, title, source_branch, destination_branch. Optional: description, close_source_branch.
  After creation, show the PR ID and URL to the user."""
