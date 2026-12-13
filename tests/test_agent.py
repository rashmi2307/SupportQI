"""Focused unit tests for the LangGraph support agent."""

import unittest

from pydantic import ValidationError

from agent.state import AgentState, QueryClassification, VALID_INTENTS


class TestAgentState(unittest.TestCase):
    """Step 1 tests for AgentState and QueryClassification."""

    def test_valid_intents_match_supported_categories(self) -> None:
        self.assertEqual(
            VALID_INTENTS,
            (
                "knowledge_query",
                "order_tracking",
                "complaint",
                "human_escalation",
            ),
        )

    def test_query_classification_accepts_all_valid_intents(self) -> None:
        for intent in VALID_INTENTS:
            parsed = QueryClassification(intent=intent)
            self.assertEqual(parsed.intent, intent)
            self.assertIsNone(parsed.order_id)

    def test_query_classification_extracts_and_normalizes_order_id(self) -> None:
        parsed = QueryClassification(intent="order_tracking", order_id="  ORD1024  ")
        self.assertEqual(parsed.intent, "order_tracking")
        self.assertEqual(parsed.order_id, "ORD1024")

        blank = QueryClassification(intent="knowledge_query", order_id="   ")
        self.assertIsNone(blank.order_id)

    def test_query_classification_rejects_unknown_intent(self) -> None:
        with self.assertRaises(ValidationError):
            QueryClassification(intent="refund_policy")  # type: ignore[arg-type]

    def test_agent_state_supports_partial_updates(self) -> None:
        initial_state: AgentState = {"query": "Where is my order ORD1024?"}
        partial_update: AgentState = {
            "intent": "order_tracking",
            "order_id": "ORD1024",
            "escalated": False,
        }
        merged_state: AgentState = {**initial_state, **partial_update}

        self.assertEqual(merged_state["query"], "Where is my order ORD1024?")
        self.assertEqual(merged_state["intent"], "order_tracking")
        self.assertEqual(merged_state["order_id"], "ORD1024")
        self.assertFalse(merged_state["escalated"])


if __name__ == "__main__":
    unittest.main()
