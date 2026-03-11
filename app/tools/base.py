"""
Base Tool interface.

All tools must inherit from BaseTool and implement the `run` method.
Tools are registered in the ToolRegistry and discovered by the LLM orchestrator.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class ToolParameter:
    """Describes a single parameter accepted by a tool."""

    def __init__(
        self,
        name: str,
        description: str,
        type_: str = "string",
        required: bool = True,
        enum: Optional[List[str]] = None,
    ):
        self.name = name
        self.description = description
        self.type_ = type_
        self.required = required
        self.enum = enum

    def to_json_schema(self) -> Dict[str, Any]:
        schema: Dict[str, Any] = {
            "type": self.type_,
            "description": self.description,
        }
        if self.enum:
            schema["enum"] = self.enum
        return schema


class BaseTool(ABC):
    """Abstract base class for all gateway tools."""

    name: str = ""          # Unique machine-readable name, e.g. "jira_search_tickets"
    description: str = ""   # What the tool does (shown to the LLM)
    parameters: List[ToolParameter] = []

    @abstractmethod
    async def run(self, **kwargs: Any) -> Dict[str, Any]:
        """
        Execute the tool with the given keyword arguments.

        Must return a dict that will be serialized and injected into the LLM context.
        """
        ...

    def to_openai_function_schema(self) -> Dict[str, Any]:
        """Return an OpenAI-style function schema for this tool."""
        properties: Dict[str, Any] = {}
        required: List[str] = []

        for param in self.parameters:
            properties[param.name] = param.to_json_schema()
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Central registry for all available tools."""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def all_tools(self) -> List[BaseTool]:
        return list(self._tools.values())

    def all_schemas(self) -> List[Dict[str, Any]]:
        return [t.to_openai_function_schema() for t in self._tools.values()]

    def names(self) -> List[str]:
        return list(self._tools.keys())


# Singleton registry used across the application
tool_registry = ToolRegistry()
