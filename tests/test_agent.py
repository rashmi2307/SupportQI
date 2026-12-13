"""Focused unit tests for the LangGraph support agent."""

import unittest

from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from agent.nodes import classify_query_node, make_classify_query_node
from agent.state import AgentState, QueryClassification, VALID_INTENTS


class FakeStructuredChatModel:
    """Deterministic chat model test double supporting with_structured_output."""

    def __init__(self, resolver) -> None:
        self._resolver = resolver
        self.requested_schema = None
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        self.requested_schema = schema

        def _invoke(prompt: str):
            self.prompts.append(prompt)
            return self._resolver(prompt)

        return RunnableLambda(_invoke)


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


class TestClassifyQueryNode(unittest.TestCase):
    """Step 2 tests for query classification node."""

    @staticmethod
    def _route_test_classifier(prompt: str) -> QueryClassification:
        customer_query = prompt.split("Customer query:\n", maxsplit=1)[-1].lower()
        if "ord1024" in customer_query:
            return QueryClassification(intent="order_tracking", order_id="ORD1024")
        if "damaged" in customer_query:
            return QueryClassification(intent="complaint", order_id=None)
        if "human" in customer_query or "manager" in customer_query:
            return QueryClassification(intent="human_escalation", order_id=None)
        return QueryClassification(intent="knowledge_query", order_id=None)

    def test_classifies_all_four_intents(self) -> None:
        fake_model = FakeStructuredChatModel(self._route_test_classifier)
        cases = [
            (
                "What is your return policy?",
                {"intent": "knowledge_query", "order_id": None},
            ),
            (
                "Where is my order ORD1024?",
                {"intent": "order_tracking", "order_id": "ORD1024"},
            ),
            (
                "My laptop arrived damaged",
                {"intent": "complaint", "order_id": None},
            ),
            (
                "I want to talk to a human manager",
                {"intent": "human_escalation", "order_id": None},
            ),
        ]

        for query, expected in cases:
            with self.subTest(query=query):
                result = classify_query_node(
                    {"query": query},
                    chat_model=fake_model,
                )
                self.assertEqual(result, expected)
                self.assertIs(fake_model.requested_schema, QueryClassification)
                self.assertIn(query, fake_model.prompts[-1])

    def test_accepts_dict_structured_output_from_runnable(self) -> None:
        runnable = RunnableLambda(
            lambda _prompt: {"intent": "order_tracking", "order_id": " ORD1024 "}
        )
        node = make_classify_query_node(chat_model=runnable)
        result = node({"query": "Track ORD1024"})
        self.assertEqual(
            result,
            {"intent": "order_tracking", "order_id": "ORD1024"},
        )

    def test_rejects_empty_or_whitespace_query(self) -> None:
        fake_model = FakeStructuredChatModel(self._route_test_classifier)
        for bad_query in ("", "   "):
            with self.subTest(bad_query=repr(bad_query)):
                with self.assertRaises(ValueError):
                    classify_query_node({"query": bad_query}, chat_model=fake_model)

    def test_raises_when_model_returns_none_or_invalid_type(self) -> None:
        none_model = RunnableLambda(lambda _prompt: None)
        with self.assertRaises(RuntimeError):
            classify_query_node({"query": "Where is my order?"}, chat_model=none_model)

        bad_type_model = RunnableLambda(lambda _prompt: "not structured")
        with self.assertRaises(TypeError):
            classify_query_node({"query": "Where is my order?"}, chat_model=bad_type_model)


if __name__ == "__main__":
    unittest.main()
