"""
POST /chat  –  Primary gateway endpoint.

Receives a user message, classifies intent, retrieves context, executes tools,
calls the appropriate LLM and returns the structured response.
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.router.intent_classifier import IntentClassifier, RouteDecision
from app.llm.orchestrator import LLMOrchestrator
from app.observability.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)

# Singletons created once per process
_classifier = IntentClassifier()
_orchestrator = LLMOrchestrator()


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    user: str = Field(..., description="User identifier (login or display name)")
    message: str = Field(..., min_length=1, max_length=8192, description="User message")
    context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional additional context (channel, project, etc.)",
    )


class ChatResponse(BaseModel):
    answer: str
    source: str = Field(description="'local_llm' or 'external_llm'")
    tools_used: List[str] = Field(default_factory=list)
    route_reason: str = Field(description="Why this route was chosen")
    request_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Route handler
# ---------------------------------------------------------------------------

@router.post("", response_model=ChatResponse, summary="Send a message to the AI Gateway")
async def chat(body: ChatRequest):
    """
    Main chat endpoint consumed by the Mattermost plugin.

    Flow:
    1. Classify the intent of the message.
    2. If internal → retrieve context (RAG + tools) + call local LLM.
    3. If external → optional content filter + call external LLM.
    4. Return structured response.
    """
    logger.info("chat_request", user=body.user, message_len=len(body.message))

    try:
        # 1. Classify
        decision: RouteDecision = await _classifier.classify(body.message)
        logger.info(
            "routing_decision",
            destination=decision.destination,
            reason=decision.reason,
            confidence=decision.confidence,
        )

        # 2. Orchestrate
        result = await _orchestrator.run(
            user=body.user,
            message=body.message,
            decision=decision,
            extra_context=body.context or {},
        )

        return ChatResponse(
            answer=result.answer,
            source=result.source,
            tools_used=result.tools_used,
            route_reason=decision.reason,
        )

    except ValueError as exc:
        logger.warning("chat_validation_error", error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("chat_error", error=str(exc))
        raise HTTPException(status_code=500, detail="Gateway error. See logs.") from exc
