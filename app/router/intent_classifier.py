"""
Intent Classifier (Router).

Decide whether a message should be answered by the LOCAL LLM (internal
company knowledge) or an EXTERNAL LLM (general-purpose knowledge).

Strategy used: hybrid approach
  1. Fast keyword/regex rule layer  →  immediate decision if confident
  2. LLM-based classification        →  fallback for ambiguous messages

The two-step approach avoids an extra LLM round-trip for clear-cut cases
while still handling nuanced queries correctly.
"""

import re
from dataclasses import dataclass, field

from app.config import get_settings
from app.observability.logger import get_logger
from app.observability.metrics import ROUTING_DECISIONS

settings = get_settings()
logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

DESTINATION_LOCAL = "local"
DESTINATION_EXTERNAL = "external"


@dataclass
class RouteDecision:
    destination: str            # DESTINATION_LOCAL | DESTINATION_EXTERNAL
    reason: str                 # Human-readable explanation
    confidence: float           # 0.0 – 1.0
    matched_keywords: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class IntentClassifier:
    """Two-stage intent classifier."""

    def __init__(self):
        self._keyword_patterns = self._build_keyword_patterns()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def classify(self, message: str) -> RouteDecision:
        """
        Classify *message* and return a RouteDecision.

        Uses only the fast rule-based stage — the LLM-based fallback was
        removed because it added a full extra LLM round-trip (~30-120 s on
        local hardware) for every ambiguous query, with negligible accuracy
        gain over the keyword layer.
        """
        decision = self._rule_based_classify(message)
        logger.debug(
            "classifier_rule_match",
            destination=decision.destination,
            matched=decision.matched_keywords,
            confidence=decision.confidence,
        )
        ROUTING_DECISIONS.labels(destination=decision.destination).inc()
        return decision

    # ------------------------------------------------------------------
    # Stage 1 – Rule-based
    # ------------------------------------------------------------------

    def _rule_based_classify(self, message: str) -> RouteDecision:
        msg_lower = message.lower()
        matched: list[str] = []

        for keyword, pattern in self._keyword_patterns.items():
            if pattern.search(msg_lower):
                matched.append(keyword)

        if matched:
            return RouteDecision(
                destination=DESTINATION_LOCAL,
                reason=f"Internal keywords detected: {', '.join(matched[:5])}",
                confidence=min(0.5 + len(matched) * 0.15, 1.0),
                matched_keywords=matched,
            )

        return RouteDecision(
            destination=DESTINATION_EXTERNAL,
            reason="No internal keywords detected; defaulting to external LLM.",
            confidence=0.6,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_keyword_patterns(self) -> dict[str, re.Pattern]:
        """
        Build keyword patterns.
        Each pattern matches the keyword and its common plural (optional trailing 's').
        Example: "bug" also matches "bugs", "ticket" matches "tickets".
        """
        return {
            kw: re.compile(r"\b" + re.escape(kw) + r"s?\b", re.IGNORECASE)
            for kw in settings.INTERNAL_KEYWORDS
        }
