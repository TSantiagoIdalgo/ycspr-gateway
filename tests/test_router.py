"""Tests for the intent classifier."""

import pytest

from app.router.intent_classifier import IntentClassifier, DESTINATION_LOCAL, DESTINATION_EXTERNAL


@pytest.fixture
def classifier():
    return IntentClassifier()


class TestRuleBasedClassifier:
    """Unit tests for the rule-based stage (no LLM calls)."""

    @pytest.mark.parametrize("message,expected_destination", [
        ("Show me all open bugs in the BACKEND project", DESTINATION_LOCAL),
        ("What is the endpoint to create a user in the auth service?", DESTINATION_LOCAL),
        ("How do I use the Jira API?", DESTINATION_LOCAL),
        ("What is the architecture of our microservices?", DESTINATION_LOCAL),
        ("Tell me about our internal APIs", DESTINATION_LOCAL),
        ("How does Python's asyncio work?", DESTINATION_EXTERNAL),
        ("What is the time complexity of quicksort?", DESTINATION_EXTERNAL),
        ("Explain me how REST works", DESTINATION_EXTERNAL),
    ])
    @pytest.mark.asyncio
    async def test_rule_based_routing(
        self, classifier: IntentClassifier, message: str, expected_destination: str
    ):
        decision = classifier._rule_based_classify(message)
        assert decision.destination == expected_destination, (
            f"Expected {expected_destination} for: '{message}' "
            f"but got {decision.destination} (reason: {decision.reason})"
        )

    def test_high_confidence_for_multiple_keywords(self, classifier: IntentClassifier):
        message = "Show me all open Jira bugs in the service pipeline for this sprint"
        decision = classifier._rule_based_classify(message)
        assert decision.destination == DESTINATION_LOCAL
        assert decision.confidence >= 0.8

    def test_matched_keywords_populated(self, classifier: IntentClassifier):
        message = "Search for jira tickets related to the API"
        decision = classifier._rule_based_classify(message)
        assert len(decision.matched_keywords) >= 2
