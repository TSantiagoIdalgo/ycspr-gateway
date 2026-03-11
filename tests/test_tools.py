"""Tests for the content filter and tool registry."""

import pytest

from app.security.content_filter import check_for_sensitive_content, ContentFilterViolation, sanitize_for_external
from app.tools.base import BaseTool, ToolParameter, ToolRegistry
from typing import Any, Dict


# ---------------------------------------------------------------------------
# Content filter tests
# ---------------------------------------------------------------------------

class TestContentFilter:
    def test_clean_message_passes(self):
        """A normal message should not raise."""
        check_for_sensitive_content("How do I create a user via the REST API?")

    def test_password_in_message_raises(self):
        with pytest.raises(ContentFilterViolation):
            check_for_sensitive_content("The password: supersecret123")

    def test_api_key_in_message_raises(self):
        with pytest.raises(ContentFilterViolation):
            check_for_sensitive_content("Use api_key=sk-abcdef1234567890abcdef1234567890")

    def test_openai_key_shape_raises(self):
        with pytest.raises(ContentFilterViolation):
            check_for_sensitive_content("My key is sk-abcdefghijklmnopqrstuvwxyz123456")

    def test_sanitize_replaces_sensitive_content(self):
        text = "Use password: hunter2 to login"
        sanitized = sanitize_for_external(text)
        assert "hunter2" not in sanitized
        assert "[REDACTED]" in sanitized

    def test_sanitize_clean_message_unchanged(self):
        msg = "What is the list users endpoint?"
        assert sanitize_for_external(msg) == msg


# ---------------------------------------------------------------------------
# Tool registry tests
# ---------------------------------------------------------------------------

class EchoTool(BaseTool):
    name = "echo"
    description = "Echoes the input back"
    parameters = [
        ToolParameter("message", "Message to echo"),
        ToolParameter("repeat", "How many times", type_="integer", required=False),
    ]

    async def run(self, message: str, repeat: int = 1) -> Dict[str, Any]:
        return {"echo": message * repeat}


class TestToolRegistry:
    def setup_method(self):
        self.registry = ToolRegistry()
        self.registry.register(EchoTool())

    def test_get_registered_tool(self):
        tool = self.registry.get("echo")
        assert tool is not None
        assert tool.name == "echo"

    def test_get_unknown_tool_returns_none(self):
        assert self.registry.get("nonexistent") is None

    def test_all_tools_returns_list(self):
        tools = self.registry.all_tools()
        assert len(tools) == 1

    def test_schema_has_correct_structure(self):
        schemas = self.registry.all_schemas()
        assert len(schemas) == 1
        schema = schemas[0]
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "echo"
        assert "parameters" in schema["function"]

    def test_required_params_in_schema(self):
        schema = self.registry.all_schemas()[0]
        required = schema["function"]["parameters"]["required"]
        assert "message" in required
        assert "repeat" not in required

    @pytest.mark.asyncio
    async def test_tool_execution(self):
        tool = self.registry.get("echo")
        result = await tool.run(message="hello", repeat=2)
        assert result["echo"] == "hellohello"
