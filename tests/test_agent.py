"""Focused unit tests for the LangGraph support agent."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from agent.graph import compile_agent_graph, run_agent
from agent.nodes import (
    classify_query_node,
    complaint_node,
    human_escalation_node,
    make_classify_query_node,
    make_complaint_node,
    make_human_escalation_node,
    make_order_lookup_node,
    make_rag_node,
    order_lookup_node,
    rag_node,
)
from agent.routing import (
    CLASSIFY_QUERY_NODE,
    COMPLAINT_NODE,
    HUMAN_ESCALATION_NODE,
    INTENT_TO_NODE,
    ORDER_LOOKUP_NODE,
    RAG_NODE,
    route_query,
)
from agent.state import AgentState, QueryClassification, VALID_INTENTS
from agent.tools import DEFAULT_ORDERS, create_support_ticket, get_order_details, lookup_order
from database.models import initialize_database
from database.operations import get_ticket
from rag.retriever import NO_RELEVANT_ANSWER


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
                {
                    "intent": "knowledge_query",
                    "order_id": None,
                    "requested_action": "none",
                },
            ),
            (
                "Where is my order ORD1024?",
                {
                    "intent": "order_tracking",
                    "order_id": "ORD1024",
                    "requested_action": "none",
                },
            ),
            (
                "My laptop arrived damaged",
                {
                    "intent": "complaint",
                    "order_id": None,
                    "requested_action": "none",
                },
            ),
            (
                "I want to talk to a human manager",
                {
                    "intent": "human_escalation",
                    "order_id": None,
                    "requested_action": "none",
                },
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
            {
                "intent": "order_tracking",
                "order_id": "ORD1024",
                "requested_action": "none",
            },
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


class TestAgentToolsAndNodes(unittest.TestCase):
    """Step 3 tests for tools and domain action nodes."""

    def test_lookup_order_normalizes_id_and_handles_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "tools.db"
            initialize_database(db_path)

            order = get_order_details(
                "  ord1024  ",
                customer_id="CUST100",
                db_path=db_path,
            )
            self.assertIsNotNone(order)
            assert order is not None
            self.assertEqual(order["order_id"], "ORD1024")
            self.assertEqual(order["product"], "Laptop")
            self.assertEqual(order["status"], "Shipped")

            # Strict ownership prevents seeing CUST101's order.
            self.assertIsNone(
                get_order_details("ORD1025", customer_id="CUST100", db_path=db_path)
            )
            self.assertIsNone(
                lookup_order("ORD9999", customer_id="CUST100", db_path=db_path)
            )
            with self.assertRaises(ValueError):
                get_order_details("BAD-ID", customer_id="CUST100", db_path=db_path)
            with self.assertRaises(ValueError):
                get_order_details("ORD1024", customer_id="", db_path=db_path)

    def test_create_support_ticket_persists_in_sqlite_when_db_path_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "tickets.db"
            initialize_database(db_path)

            ticket = create_support_ticket(
                "Delayed delivery for my laptop",
                "complaint",
                order_id="ord1024",
                customer_id="CUST100",
                db_path=db_path,
            )
            self.assertEqual(ticket["ticket_id"], "TKT003")
            self.assertEqual(ticket["priority"], "medium")
            self.assertEqual(ticket["status"], "Open")

            stored = get_ticket("TKT003", customer_id="CUST100", db_path=db_path)
            self.assertIsNotNone(stored)
            assert stored is not None
            self.assertEqual(stored["customer_issue"], "Delayed delivery for my laptop")

    def test_create_support_ticket_sets_defaults_and_records_ticket(self) -> None:
        tickets: list[dict] = []
        complaint = create_support_ticket(
            "Screen arrived cracked",
            "complaint",
            order_id=" ord1024 ",
            ticket_store=tickets,
        )
        escalation = create_support_ticket(
            "Connect me to a supervisor",
            "human_escalation",
            ticket_store=tickets,
        )

        self.assertEqual(len(tickets), 2)
        self.assertTrue(complaint["ticket_id"].startswith("TKT-"))
        self.assertEqual(complaint["priority"], "medium")
        self.assertEqual(complaint["order_id"], "ORD1024")
        self.assertEqual(complaint["status"], "open")

        self.assertEqual(escalation["priority"], "high")
        self.assertIsNone(escalation["order_id"])

    def test_rag_node_returns_grounded_answer_and_sources(self) -> None:
        fake_chunks = [
            Document(
                page_content="Items can be returned within 30 days of delivery.",
                metadata={"source": "return_policy.pdf", "page": 0},
            )
        ]
        fake_chat = RunnableLambda(
            lambda _prompt: AIMessage(content="You can return items within 30 days.")
        )

        with patch("agent.nodes.retrieve_relevant_chunks", return_value=fake_chunks) as mock_retrieve:
            node = make_rag_node(chat_model=fake_chat)
            result = node({"query": "What is the return window?"})

        mock_retrieve.assert_called_once()
        self.assertEqual(result["answer"], "You can return items within 30 days.")
        self.assertEqual(result["sources"], [{"source": "return_policy.pdf", "page": 1}])

    def test_rag_node_falls_back_when_no_relevant_chunks_found(self) -> None:
        fake_chat = RunnableLambda(
            lambda _prompt: AIMessage(content="Should not be called")
        )
        with patch("agent.nodes.retrieve_relevant_chunks", return_value=[]):
            result = rag_node({"query": "Who won the World Cup?"}, chat_model=fake_chat)

        self.assertEqual(result["answer"], NO_RELEVANT_ANSWER)
        self.assertEqual(result["sources"], [])

    def test_order_lookup_node_handles_found_unknown_and_missing_id(self) -> None:
        node = make_order_lookup_node(orders_store=DEFAULT_ORDERS)

        found = node({"query": "Where is my order ORD1024?", "order_id": "ORD1024"})
        self.assertIsNotNone(found["order_details"])
        self.assertIn("ORD1024", found["answer"])
        self.assertIn("Shipped", found["answer"])

        unknown = node({"query": "Where is ORD9999?", "order_id": "ORD9999"})
        self.assertIsNone(unknown["order_details"])
        self.assertIn("ORD9999", unknown["answer"])

        missing = order_lookup_node(
            {"query": "Where is my order?", "order_id": None},
            orders_store=DEFAULT_ORDERS,
        )
        self.assertIsNone(missing["order_details"])
        self.assertIn("order ID", missing["answer"])

    def test_order_lookup_node_sqlite_strict_ownership_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "order_node.db"
            initialize_database(db_path)
            node = make_order_lookup_node(db_path=db_path)

            # Valid owner lookup succeeds.
            own = node(
                {
                    "query": "Where is ORD1024?",
                    "order_id": "ORD1024",
                    "customer_id": "CUST100",
                }
            )
            self.assertIsNotNone(own["order_details"])
            self.assertEqual(own["order_details"]["product"], "Laptop")
            self.assertIn("Shipped", own["answer"])

            # Cross-customer lookup is denied without leaking order info.
            other = node(
                {
                    "query": "Where is ORD1025?",
                    "order_id": "ORD1025",
                    "customer_id": "CUST100",
                }
            )
            self.assertIsNone(other["order_details"])
            self.assertNotIn("Headphones", other["answer"])
            self.assertNotIn("Delivered", other["answer"])

            # Missing customer_id is blocked under strict ownership.
            no_cust = node({"query": "Where is ORD1024?", "order_id": "ORD1024"})
            self.assertIsNone(no_cust["order_details"])
            self.assertEqual(no_cust["missing_info"], ["customer_id"])

            # Malformed order ID prompts cleanly.
            bad_id = node(
                {
                    "query": "Where is 1234?",
                    "order_id": "1234",
                    "customer_id": "CUST100",
                }
            )
            self.assertIsNone(bad_id["order_details"])
            self.assertEqual(bad_id["missing_info"], ["order_id"])

    def test_complaint_node_asks_for_missing_order_id_then_saves_to_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "complaint_node.db"
            initialize_database(db_path)
            node = make_complaint_node(db_path=db_path)

            # Missing order_id on delayed-order complaint asks follow-up question.
            prompt_state = node(
                {
                    "query": "I want to raise a complaint about my delayed order.",
                    "customer_id": "CUST100",
                    "order_id": None,
                }
            )
            self.assertIsNone(prompt_state["ticket"])
            self.assertEqual(prompt_state["missing_info"], ["order_id"])
            self.assertIn("order ID", prompt_state["answer"])

            # Once order_id is provided, ticket is persisted to SQLite.
            created_state = node(
                {
                    "query": "I want to raise a complaint about my delayed order.",
                    "customer_id": "CUST100",
                    "order_id": "ORD1024",
                }
            )
            self.assertIsNotNone(created_state["ticket"])
            assert created_state["ticket"] is not None
            self.assertEqual(created_state["ticket"]["ticket_id"], "TKT003")
            self.assertIn("TKT003", created_state["answer"])
            self.assertIsNotNone(get_ticket("TKT003", db_path=db_path))

    def test_complaint_node_requires_confirmation_for_refund_and_blocks_auto_refund(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "refund_gate.db"
            initialize_database(db_path)
            node = make_complaint_node(db_path=db_path)

            unconfirmed = node(
                {
                    "query": "Give me a refund for ORD1024",
                    "customer_id": "CUST100",
                    "order_id": "ORD1024",
                    "requested_action": "refund",
                    "confirmed": False,
                }
            )
            self.assertIsNone(unconfirmed["ticket"])
            self.assertTrue(unconfirmed["needs_confirmation"])
            self.assertIn("confirm", unconfirmed["answer"].lower())
            self.assertIn("not executed", unconfirmed["answer"].lower())

            confirmed = node(
                {
                    "query": "Yes, create a refund review request for ORD1024",
                    "customer_id": "CUST100",
                    "order_id": "ORD1024",
                    "requested_action": "refund",
                    "confirmed": True,
                }
            )
            self.assertFalse(confirmed["needs_confirmation"])
            self.assertIsNotNone(confirmed["ticket"])
            assert confirmed["ticket"] is not None
            self.assertEqual(confirmed["ticket"]["ticket_id"], "TKT003")
            self.assertIn("not executed", confirmed["answer"].lower())
            self.assertIn("TKT003", confirmed["answer"])

    def test_complaint_and_escalation_nodes_create_distinct_outcomes(self) -> None:
        tickets: list[dict] = []
        complaint_fn = make_complaint_node(ticket_store=tickets)
        escalation_fn = make_human_escalation_node(ticket_store=tickets)

        complaint_state = complaint_fn(
            {"query": "My package was damaged", "order_id": "ORD1024"}
        )
        self.assertFalse(complaint_state["escalated"])
        self.assertEqual(complaint_state["ticket"]["category"], "complaint")
        self.assertEqual(complaint_state["ticket"]["priority"], "medium")
        self.assertIn(complaint_state["ticket"]["ticket_id"], complaint_state["answer"])

        escalation_state = escalation_fn({"query": "Let me speak to a human manager"})
        self.assertTrue(escalation_state["escalated"])
        self.assertEqual(escalation_state["ticket"]["category"], "human_escalation")
        self.assertEqual(escalation_state["ticket"]["priority"], "high")
        self.assertIn(escalation_state["ticket"]["ticket_id"], escalation_state["answer"])
        self.assertEqual(len(tickets), 2)


class TestConditionalRouting(unittest.TestCase):
    """Step 4 tests for intent-based conditional routing."""

    def test_routes_every_valid_intent_to_expected_node(self) -> None:
        expected_routes = {
            "knowledge_query": RAG_NODE,
            "order_tracking": ORDER_LOOKUP_NODE,
            "complaint": COMPLAINT_NODE,
            "human_escalation": HUMAN_ESCALATION_NODE,
        }
        self.assertEqual(set(INTENT_TO_NODE), set(VALID_INTENTS))

        for intent, expected_node in expected_routes.items():
            with self.subTest(intent=intent):
                self.assertEqual(route_query({"intent": intent}), expected_node)

    def test_rejects_missing_or_unsupported_intent(self) -> None:
        for bad_state in ({}, {"intent": None}, {"intent": "unknown_intent"}):
            with self.subTest(bad_state=bad_state):
                with self.assertRaises(ValueError):
                    route_query(bad_state)  # type: ignore[arg-type]


class TestCompiledAgentGraph(unittest.TestCase):
    """Step 5 end-to-end tests for the compiled LangGraph StateGraph."""

    def _build_test_graph(self, *, rag_chunks: list[Document], tickets: list[dict]):
        classifier_model = FakeStructuredChatModel(
            TestClassifyQueryNode._route_test_classifier
        )
        rag_model = RunnableLambda(
            lambda _prompt: AIMessage(
                content="Items may be returned within 30 days with original packaging."
            )
        )
        return compile_agent_graph(
            classifier_model=classifier_model,
            rag_chat_model=rag_model,
            orders_store=DEFAULT_ORDERS,
            ticket_store=tickets,
        )

    def test_graph_routes_each_workflow_end_to_end(self) -> None:
        fake_chunks = [
            Document(
                page_content="Return items within 30 days with original packaging.",
                metadata={"source": "return_policy.pdf", "page": 1},
            )
        ]
        tickets: list[dict] = []
        graph = self._build_test_graph(rag_chunks=fake_chunks, tickets=tickets)

        with patch("agent.nodes.retrieve_relevant_chunks", return_value=fake_chunks):
            rag_state = run_agent(
                "What is your return policy?",
                compiled_graph=graph,
            )
            order_state = run_agent(
                "Where is my order ORD1024?",
                compiled_graph=graph,
            )
            complaint_state = run_agent(
                "My laptop arrived damaged",
                compiled_graph=graph,
            )
            escalation_state = run_agent(
                "I want to speak to a human manager",
                compiled_graph=graph,
            )

        self.assertEqual(rag_state["intent"], "knowledge_query")
        self.assertEqual(
            rag_state["answer"],
            "Items may be returned within 30 days with original packaging.",
        )
        self.assertEqual(rag_state["sources"], [{"source": "return_policy.pdf", "page": 2}])
        self.assertNotIn("ticket", rag_state)

        self.assertEqual(order_state["intent"], "order_tracking")
        self.assertEqual(order_state["order_id"], "ORD1024")
        self.assertEqual(order_state["order_details"]["status"], "Shipped")
        self.assertIn("ORD1024", order_state["answer"])
        self.assertNotIn("ticket", order_state)

        self.assertEqual(complaint_state["intent"], "complaint")
        self.assertFalse(complaint_state["escalated"])
        self.assertEqual(complaint_state["ticket"]["category"], "complaint")
        self.assertIn(complaint_state["ticket"]["ticket_id"], complaint_state["answer"])

        self.assertEqual(escalation_state["intent"], "human_escalation")
        self.assertTrue(escalation_state["escalated"])
        self.assertEqual(escalation_state["ticket"]["category"], "human_escalation")
        self.assertEqual(escalation_state["ticket"]["priority"], "high")
        self.assertIn(
            escalation_state["ticket"]["ticket_id"], escalation_state["answer"]
        )
        self.assertEqual(len(tickets), 2)

    def test_graph_executes_only_selected_branch_node(self) -> None:
        tickets: list[dict] = []

        def _classifier(prompt: str) -> QueryClassification:
            customer_query = prompt.split("Customer query:\n", maxsplit=1)[-1].lower()
            if "order" in customer_query and "ord1024" in customer_query:
                return QueryClassification(intent="order_tracking", order_id="ORD1024")
            if "order" in customer_query:
                return QueryClassification(intent="order_tracking", order_id=None)
            if "damaged" in customer_query:
                return QueryClassification(intent="complaint", order_id=None)
            if "human" in customer_query:
                return QueryClassification(intent="human_escalation", order_id=None)
            return QueryClassification(intent="knowledge_query", order_id=None)

        graph = compile_agent_graph(
            classifier_model=FakeStructuredChatModel(_classifier),
            rag_chat_model=RunnableLambda(
                lambda _prompt: AIMessage(content="Grounded answer.")
            ),
            orders_store=DEFAULT_ORDERS,
            ticket_store=tickets,
        )

        expected_sequences = {
            "What is the return policy?": [CLASSIFY_QUERY_NODE, RAG_NODE],
            "Where is my order ORD1024?": [CLASSIFY_QUERY_NODE, ORDER_LOOKUP_NODE],
            "My package arrived damaged": [CLASSIFY_QUERY_NODE, COMPLAINT_NODE],
            "Connect me to a human": [CLASSIFY_QUERY_NODE, HUMAN_ESCALATION_NODE],
        }

        fake_chunks = [
            Document(
                page_content="Return policy text.",
                metadata={"source": "return_policy.pdf", "page": 0},
            )
        ]
        with patch("agent.nodes.retrieve_relevant_chunks", return_value=fake_chunks):
            for query, expected_nodes in expected_sequences.items():
                with self.subTest(query=query):
                    executed_nodes = [
                        list(step.keys())[0]
                        for step in graph.stream({"query": query})
                    ]
                    self.assertEqual(executed_nodes, expected_nodes)

    def test_run_agent_rejects_empty_query(self) -> None:
        with self.assertRaises(ValueError):
            run_agent("   ")

    def test_graph_runs_sqlite_tools_with_ownership_and_persistence(self) -> None:
        def _phase4_classifier(prompt: str) -> QueryClassification:
            customer_query = prompt.split("Customer query:\n", maxsplit=1)[-1].lower()
            order_id = None
            if "ord1024" in customer_query:
                order_id = "ORD1024"
            elif "ord1025" in customer_query:
                order_id = "ORD1025"

            if "refund" in customer_query:
                return QueryClassification(
                    intent="complaint",
                    order_id=order_id,
                    requested_action="refund",
                )
            if "complaint" in customer_query or "delayed" in customer_query:
                return QueryClassification(
                    intent="complaint",
                    order_id=order_id,
                    requested_action="none",
                )
            if "order" in customer_query:
                return QueryClassification(
                    intent="order_tracking",
                    order_id=order_id,
                    requested_action="none",
                )
            return QueryClassification(
                intent="knowledge_query",
                order_id=None,
                requested_action="none",
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "e2e_supportqi.db"
            initialize_database(db_path)
            graph = compile_agent_graph(
                classifier_model=FakeStructuredChatModel(_phase4_classifier),
                db_path=db_path,
            )

            # 1. Strict ownership order lookup: own order succeeds, other customer's denied.
            own_order = run_agent(
                "Where is my order ORD1024?",
                customer_id="CUST100",
                compiled_graph=graph,
            )
            self.assertEqual(own_order["order_details"]["product"], "Laptop")
            self.assertEqual(own_order["order_details"]["status"], "Shipped")

            other_order = run_agent(
                "Where is my order ORD1025?",
                customer_id="CUST100",
                compiled_graph=graph,
            )
            self.assertIsNone(other_order["order_details"])
            self.assertNotIn("Headphones", other_order["answer"])
            self.assertNotIn("Delivered", other_order["answer"])

            # 2. Delayed-order complaint without order_id asks for missing info first.
            turn1 = run_agent(
                "I want to raise a complaint about my delayed order.",
                customer_id="CUST100",
                compiled_graph=graph,
            )
            self.assertEqual(turn1["intent"], "complaint")
            self.assertEqual(turn1["missing_info"], ["order_id"])
            self.assertIsNone(turn1["ticket"])
            self.assertIsNone(get_ticket("TKT003", db_path=db_path))

            # 3. Follow-up with order_id saves ticket TKT003 to SQLite and returns its ID.
            turn2 = run_agent(
                "My delayed order is ORD1024",
                customer_id="CUST100",
                compiled_graph=graph,
            )
            self.assertIsNotNone(turn2["ticket"])
            assert turn2["ticket"] is not None
            self.assertEqual(turn2["ticket"]["ticket_id"], "TKT003")
            self.assertIn("TKT003", turn2["answer"])
            persisted = get_ticket("TKT003", customer_id="CUST100", db_path=db_path)
            self.assertIsNotNone(persisted)
            assert persisted is not None
            self.assertEqual(persisted["order_id"], "ORD1024")
            self.assertEqual(persisted["status"], "Open")

            # 4. Refund request requires confirmation and never executes an automated refund.
            unconfirmed_refund = run_agent(
                "Give me a refund for ORD1024",
                customer_id="CUST100",
                compiled_graph=graph,
            )
            self.assertTrue(unconfirmed_refund["needs_confirmation"])
            self.assertIsNone(unconfirmed_refund["ticket"])
            self.assertIsNone(get_ticket("TKT004", db_path=db_path))

            confirmed_refund = run_agent(
                "Confirm refund review request for ORD1024",
                customer_id="CUST100",
                confirmed=True,
                compiled_graph=graph,
            )
            self.assertFalse(confirmed_refund["needs_confirmation"])
            self.assertIsNotNone(confirmed_refund["ticket"])
            assert confirmed_refund["ticket"] is not None
            self.assertEqual(confirmed_refund["ticket"]["ticket_id"], "TKT004")
            self.assertIn("not executed", confirmed_refund["answer"].lower())
            self.assertIsNotNone(
                get_ticket("TKT004", customer_id="CUST100", db_path=db_path)
            )


if __name__ == "__main__":
    unittest.main()
