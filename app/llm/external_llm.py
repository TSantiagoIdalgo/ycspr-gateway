"""
OpenAI client for AI Gateway.
All outbound calls to OpenAI are serialised through this module.
"""

import json
import time
from typing import Any, Dict, List, Optional

import httpx

from app.llm.base import BaseLLMClient, LLMMessage, LLMResponse
from app.config import get_settings
from app.observability.logger import get_logger
from app.observability.metrics import LLM_CALLS_TOTAL, LLM_LATENCY

settings = get_settings()
logger = get_logger(__name__)


def _serialize_llm_msg(m: LLMMessage) -> Dict[str, Any]:
    """Serialize an LLMMessage to the OpenAI-compatible API wire format.

    For role 'assistant' with tool_calls: includes the 'tool_calls' array.
    For role 'tool': includes 'tool_call_id' and 'name'.
    """
    d: Dict[str, Any] = {"role": m.role, "content": m.content or ""}

    if m.role == "assistant" and m.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                },
            }
            for tc in m.tool_calls
        ]

    if m.role == "tool":
        if m.tool_call_id:
            d["tool_call_id"] = m.tool_call_id
        if m.name:
            d["name"] = m.name

    return d


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

class OpenAIClient(BaseLLMClient):
    """Thin async client for the OpenAI Chat Completions API."""

    provider = "openai"

    def __init__(self, api_key: Optional[str] = None):
        key = api_key or settings.OPENAI_API_KEY
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        self._model = settings.OPENAI_MODEL
        self._http = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            timeout=60,
        )

    async def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": [_serialize_llm_msg(m) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        start = time.perf_counter()
        try:
            resp = await self._http.post(
                "https://api.openai.com/v1/chat/completions", json=payload
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # Include response body so callers can detect quota/billing errors
            try:
                body = exc.response.json()
                detail = body.get("error", {}).get("message", "") or body.get("error", {}).get("code", "")
            except Exception:
                detail = exc.response.text
            logger.error("openai_error", error=str(exc), detail=detail)
            raise RuntimeError(f"OpenAI request failed: {exc} | {detail}") from exc
        except httpx.HTTPError as exc:
            logger.error("openai_error", error=str(exc))
            raise RuntimeError(f"OpenAI request failed: {exc}") from exc

        latency = time.perf_counter() - start
        LLM_CALLS_TOTAL.labels(provider=self.provider).inc()
        LLM_LATENCY.labels(provider=self.provider).observe(latency)

        data = resp.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})

        raw_tool_calls = msg.get("tool_calls") or []
        tool_calls = [
            {
                "id": tc.get("id", ""),
                "name": tc["function"]["name"],
                "arguments": json.loads(tc["function"].get("arguments", "{}")),
            }
            for tc in raw_tool_calls
        ]

        usage = data.get("usage", {})
        logger.info(
            "openai_response",
            model=self._model,
            latency_ms=round(latency * 1000, 1),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )

        return LLMResponse(
            content=msg.get("content") or "",
            model=self._model,
            provider=self.provider,
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason", "stop"),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )


def get_openai_client(api_key: Optional[str] = None) -> OpenAIClient:
    """Return an OpenAIClient using the provided key or OPENAI_API_KEY from settings."""
    return OpenAIClient(api_key=api_key)


