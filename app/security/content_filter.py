"""
Content security filter.

Prevents private/sensitive information from leaking to external LLM providers.
Runs before any external call is made.
"""

import re
from typing import List

from app.config import get_settings
from app.observability.logger import get_logger
from app.observability.metrics import CONTENT_FILTER_BLOCKS

settings = get_settings()
logger = get_logger(__name__)

# Pre-compile patterns once at module load
_COMPILED_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in settings.SENSITIVE_PATTERNS
]

# Additional hard-coded patterns for common credential forms
_EXTRA_PATTERNS: List[re.Pattern] = [
    re.compile(r"sk-[A-Za-z0-9]{20,}", re.IGNORECASE),       # OpenAI key shape
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+"),    # JWT tokens
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z]{2,}\b"),  # email (optional)
]

ALL_PATTERNS = _COMPILED_PATTERNS + _EXTRA_PATTERNS


class ContentFilterViolation(Exception):
    """Raised when a message contains content that must not be forwarded externally."""

    def __init__(self, matched_pattern: str):
        self.matched_pattern = matched_pattern
        super().__init__(f"Content filter blocked message (matched: {matched_pattern})")


def check_for_sensitive_content(text: str) -> None:
    """
    Scan *text* for sensitive patterns.

    Raises ContentFilterViolation if any pattern matches.
    Caller is responsible for deciding what to do (block, reroute, etc.).
    """
    if not settings.ENABLE_CONTENT_FILTER:
        return

    for pattern in ALL_PATTERNS:
        match = pattern.search(text)
        if match:
            CONTENT_FILTER_BLOCKS.inc()
            logger.warning(
                "Content filter triggered",
                pattern=pattern.pattern,
                snippet=text[max(0, match.start() - 10): match.end() + 10],
            )
            raise ContentFilterViolation(matched_pattern=pattern.pattern)


def sanitize_for_external(text: str) -> str:
    """
    Return a sanitised version of *text* safe to forward to external providers.

    Replaces matched sensitive content with placeholders instead of raising.
    Useful for logging/auditing purposes.
    """
    sanitized = text
    for pattern in ALL_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized
