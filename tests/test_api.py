"""Integration tests for the SupportQI FastAPI backend."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from agent.state import QueryClassification
from backend.main import create_app
from backend.schemas import ChatRequest, CreateTicketRequest


class FakeStructuredClassifier:
    """Deterministic structured classifier test double for API tests."""

    def with_structured_output(self, _schema):
        def _classify(prompt: str) -> QueryClassification:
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
            if "human" in customer_query or "manager" in customer_query:
                return QueryClassification(
                    intent="human_escalation",
                    order_id=order_id,
                    requested_action="none",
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

        return RunnableLambda(_classify)


class TestApiSchemasAndHealth(unittest.TestCase):
    """Step 1 tests for Pydantic schemas, app startup, and GET /health."""

    def test_chat_and_ticket_schemas_reject_whitespace_inputs(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest(query="   ")

        with self.assertRaises(ValidationError):
            CreateTicketRequest(customer_issue="   ")

        parsed_chat = ChatRequest(
            query="  Where is my order ORD1024?  ",
            customer_id="  CUST100 ",
            order_id="   ",
        )
        self.assertEqual(parsed_chat.query, "Where is my order ORD1024?")
        self.assertEqual(parsed_chat.customer_id, "CUST100")
        self.assertIsNone(parsed_chat.order_id)

    def test_health_endpoint_initializes_database_and_returns_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "api_health.db"
            application = create_app(db_path=db_path)

            with TestClient(application) as client:
                response = client.get("/health")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json(),
                {"status": "ok", "database": "connected"},
            )
            self.assertTrue(db_path.exists())
            self.assertIsNotNone(application.state.agent_graph)


class TestChatEndpoint(unittest.TestCase):
    """Step 2 tests for POST /chat across all LangGraph workflows."""

    def _create_test_app(self, db_path: Path):
        return create_app(
            db_path=db_path,
            classifier_model=FakeStructuredClassifier(),
            rag_chat_model=RunnableLambda(
                lambda _prompt: AIMessage(
                    content="Returns are accepted within 30 days of delivery."
                )
            ),
        )

    def test_chat_handles_knowledge_query_with_sources(self) -> None:
        fake_chunks = [
            Document(
                page_content="Returns are accepted within 30 days.",
                metadata={"source": "return_policy.pdf", "page": 0},
            )
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = self._create_test_app(Path(tmp_dir) / "chat_rag.db")
            with patch("agent.nodes.retrieve_relevant_chunks", return_value=fake_chunks):
                with TestClient(application) as client:
                    response = client.post(
                        "/chat",
                        json={"query": "What is your return policy?"},
                    )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["intent"], "knowledge_query")
        self.assertEqual(body["answer"], "Returns are accepted within 30 days of delivery.")
        self.assertEqual(body["sources"], [{"source": "return_policy.pdf", "page": 1}])

    def test_chat_handles_order_tracking_with_strict_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = self._create_test_app(Path(tmp_dir) / "chat_orders.db")
            with TestClient(application) as client:
                own = client.post(
                    "/chat",
                    json={
                        "query": "Where is my order ORD1024?",
                        "customer_id": "CUST100",
                    },
                )
                other = client.post(
                    "/chat",
                    json={"query": "Where is my order ORD1025?"},
                    headers={"X-Customer-Id": "CUST100"},
                )

        self.assertEqual(own.status_code, 200)
        self.assertEqual(own.json()["intent"], "order_tracking")
        self.assertEqual(own.json()["order_details"]["product"], "Laptop")
        self.assertIn("Shipped", own.json()["answer"])

        self.assertEqual(other.status_code, 200)
        self.assertIsNone(other.json()["order_details"])
        self.assertNotIn("Headphones", other.json()["answer"])

    def test_chat_handles_complaint_missing_info_escalation_and_refund_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = self._create_test_app(Path(tmp_dir) / "chat_tickets.db")
            with TestClient(application) as client:
                missing = client.post(
                    "/chat",
                    json={
                        "query": "I want to raise a complaint about my delayed order.",
                        "customer_id": "CUST100",
                    },
                )
                created = client.post(
                    "/chat",
                    json={
                        "query": "My delayed order is ORD1024",
                        "customer_id": "CUST100",
                    },
                )
                escalated = client.post(
                    "/chat",
                    json={
                        "query": "Connect me to a human manager",
                        "customer_id": "CUST100",
                    },
                )
                refund_unconfirmed = client.post(
                    "/chat",
                    json={
                        "query": "Give me a refund for ORD1024",
                        "customer_id": "CUST100",
                    },
                )
                refund_confirmed = client.post(
                    "/chat",
                    json={
                        "query": "Confirm refund request for ORD1024",
                        "customer_id": "CUST100",
                        "confirmed": True,
                    },
                )

        self.assertEqual(missing.status_code, 200)
        self.assertEqual(missing.json()["missing_info"], ["order_id"])
        self.assertIsNone(missing.json()["ticket"])

        self.assertEqual(created.status_code, 200)
        self.assertEqual(created.json()["ticket"]["ticket_id"], "TKT005")

        self.assertEqual(escalated.status_code, 200)
        self.assertTrue(escalated.json()["escalated"])
        self.assertEqual(escalated.json()["ticket"]["ticket_id"], "TKT006")

        self.assertEqual(refund_unconfirmed.status_code, 200)
        self.assertTrue(refund_unconfirmed.json()["needs_confirmation"])
        self.assertIsNone(refund_unconfirmed.json()["ticket"])

        self.assertEqual(refund_confirmed.status_code, 200)
        self.assertFalse(refund_confirmed.json()["needs_confirmation"])
        self.assertEqual(refund_confirmed.json()["ticket"]["ticket_id"], "TKT007")

    def test_chat_rejects_blank_query_with_422(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = self._create_test_app(Path(tmp_dir) / "chat_validation.db")
            with TestClient(application) as client:
                response = client.post("/chat", json={"query": "   "})

        self.assertEqual(response.status_code, 422)


class TestOrdersEndpoint(unittest.TestCase):
    """Step 3 tests for GET /orders/{order_id}."""

    def test_get_order_succeeds_for_owner_via_query_or_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = create_app(db_path=Path(tmp_dir) / "orders_api.db")
            with TestClient(application) as client:
                via_query = client.get("/orders/ord1024?customer_id=CUST100")
                via_header = client.get(
                    "/orders/ORD1025",
                    headers={"X-Customer-Id": "CUST101"},
                )

        self.assertEqual(via_query.status_code, 200)
        self.assertEqual(via_query.json()["order_id"], "ORD1024")
        self.assertEqual(via_query.json()["product"], "Laptop")
        self.assertEqual(via_query.json()["status"], "Shipped")

        self.assertEqual(via_header.status_code, 200)
        self.assertEqual(via_header.json()["order_id"], "ORD1025")
        self.assertEqual(via_header.json()["product"], "Headphones")
        self.assertEqual(via_header.json()["status"], "Delivered")

    def test_get_order_denies_other_customer_missing_identity_and_bad_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = create_app(db_path=Path(tmp_dir) / "orders_guard.db")
            with TestClient(application) as client:
                cross_customer = client.get(
                    "/orders/ORD1025",
                    headers={"X-Customer-Id": "CUST100"},
                )
                unknown_order = client.get(
                    "/orders/ORD9999",
                    headers={"X-Customer-Id": "CUST100"},
                )
                missing_identity = client.get("/orders/ORD1024")
                malformed_id = client.get(
                    "/orders/1234",
                    headers={"X-Customer-Id": "CUST100"},
                )
                conflicting_identity = client.get(
                    "/orders/ORD1024?customer_id=CUST101",
                    headers={"X-Customer-Id": "CUST100"},
                )

        self.assertEqual(cross_customer.status_code, 404)
        self.assertEqual(unknown_order.status_code, 404)
        self.assertEqual(cross_customer.json(), unknown_order.json())
        self.assertEqual(missing_identity.status_code, 401)
        self.assertEqual(malformed_id.status_code, 400)
        self.assertEqual(conflicting_identity.status_code, 400)

    def test_admin_order_endpoints_return_all_customers_orders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = create_app(db_path=Path(tmp_dir) / "admin_orders_api.db")
            with TestClient(application) as client:
                all_orders = client.get("/admin/orders")
                filtered_orders = client.get("/admin/orders?customer_id=CUST102")
                any_order = client.get("/admin/orders/ORD1025")
                missing = client.get("/admin/orders/ORD9999")
                bad_id = client.get("/admin/orders/1234")

        self.assertEqual(all_orders.status_code, 200)
        self.assertEqual(len(all_orders.json()), 6)
        self.assertEqual(
            [o["order_id"] for o in filtered_orders.json()],
            ["ORD1027", "ORD1029"],
        )
        self.assertEqual(any_order.status_code, 200)
        self.assertEqual(any_order.json()["customer_id"], "CUST101")
        self.assertEqual(any_order.json()["product"], "Headphones")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(bad_id.status_code, 400)


class TestTicketsEndpoint(unittest.TestCase):
    """Step 4 tests for POST /tickets and GET /tickets/{ticket_id}."""

    def test_create_and_retrieve_ticket_in_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = create_app(db_path=Path(tmp_dir) / "tickets_api.db")
            with TestClient(application) as client:
                seeded = client.get("/tickets/tkt001")
                created = client.post(
                    "/tickets",
                    json={
                        "customer_issue": "Delayed shipping on laptop",
                        "order_id": "ord1024",
                        "customer_id": "CUST100",
                    },
                )
                fetched_owner = client.get(
                    "/tickets/TKT005",
                    headers={"X-Customer-Id": "CUST100"},
                )
                fetched_other = client.get(
                    "/tickets/TKT005",
                    headers={"X-Customer-Id": "CUST101"},
                )
                all_tickets = client.get("/tickets")
                open_escalations = client.get(
                    "/tickets?status=Open&category=human_escalation"
                )

        self.assertEqual(seeded.status_code, 200)
        self.assertEqual(seeded.json()["ticket_id"], "TKT001")
        self.assertEqual(seeded.json()["status"], "Open")

        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.json()["ticket_id"], "TKT005")
        self.assertEqual(created.json()["order_id"], "ORD1024")
        self.assertEqual(created.json()["status"], "Open")

        self.assertEqual(fetched_owner.status_code, 200)
        self.assertEqual(fetched_owner.json()["customer_issue"], "Delayed shipping on laptop")
        self.assertEqual(fetched_other.status_code, 404)

        self.assertEqual(all_tickets.status_code, 200)
        self.assertEqual(
            [t["ticket_id"] for t in all_tickets.json()],
            ["TKT001", "TKT002", "TKT003", "TKT004", "TKT005"],
        )
        self.assertEqual(open_escalations.status_code, 200)
        self.assertEqual(
            [t["ticket_id"] for t in open_escalations.json()],
            ["TKT003"],
        )

    def test_ticket_endpoints_validate_inputs_and_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = create_app(db_path=Path(tmp_dir) / "tickets_guard.db")
            with TestClient(application) as client:
                blank_issue = client.post("/tickets", json={"customer_issue": "   "})
                bad_order = client.post(
                    "/tickets",
                    json={"customer_issue": "Late parcel", "order_id": "BAD"},
                )
                cross_customer_order = client.post(
                    "/tickets",
                    json={
                        "customer_issue": "Checking someone else's order",
                        "order_id": "ORD1025",
                        "customer_id": "CUST100",
                    },
                )
                missing_ticket = client.get("/tickets/TKT999")

        self.assertEqual(blank_issue.status_code, 422)
        self.assertEqual(bad_order.status_code, 400)
        self.assertEqual(cross_customer_order.status_code, 403)
        self.assertEqual(missing_ticket.status_code, 404)


class TestEndToEndApiWorkflow(unittest.TestCase):
    """Step 5 end-to-end tests across all FastAPI routes sharing one SQLite DB."""

    def test_full_api_workflow_without_streamlit(self) -> None:
        fake_chunks = [
            Document(
                page_content="Standard shipping takes 3 to 5 business days.",
                metadata={"source": "shipping_policy.pdf", "page": 0},
            )
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            application = create_app(
                db_path=Path(tmp_dir) / "e2e_api.db",
                classifier_model=FakeStructuredClassifier(),
                rag_chat_model=RunnableLambda(
                    lambda _prompt: AIMessage(
                        content="Standard shipping takes 3 to 5 business days."
                    )
                ),
            )
            with patch("agent.nodes.retrieve_relevant_chunks", return_value=fake_chunks):
                with TestClient(application) as client:
                    health = client.get("/health")
                    rag_chat = client.post(
                        "/chat",
                        json={"query": "How long does shipping take?"},
                    )
                    order_api = client.get(
                        "/orders/ORD1024",
                        headers={"X-Customer-Id": "CUST100"},
                    )
                    complaint_step1 = client.post(
                        "/chat",
                        json={
                            "query": "I want to raise a complaint about my delayed order.",
                            "customer_id": "CUST100",
                        },
                    )
                    complaint_step2 = client.post(
                        "/chat",
                        json={
                            "query": "My delayed order is ORD1024",
                            "customer_id": "CUST100",
                        },
                    )
                    ticket_lookup = client.get(
                        "/tickets/TKT005",
                        headers={"X-Customer-Id": "CUST100"},
                    )
                    direct_ticket = client.post(
                        "/tickets",
                        json={
                            "customer_issue": "Follow-up request",
                            "customer_id": "CUST100",
                        },
                    )
                    direct_ticket_lookup = client.get("/tickets/TKT006")

        self.assertEqual(health.status_code, 200)
        self.assertEqual(rag_chat.status_code, 200)
        self.assertEqual(rag_chat.json()["intent"], "knowledge_query")
        self.assertEqual(
            rag_chat.json()["sources"], [{"source": "shipping_policy.pdf", "page": 1}]
        )

        self.assertEqual(order_api.status_code, 200)
        self.assertEqual(order_api.json()["product"], "Laptop")

        self.assertEqual(complaint_step1.json()["missing_info"], ["order_id"])
        self.assertEqual(complaint_step2.json()["ticket"]["ticket_id"], "TKT005")

        self.assertEqual(ticket_lookup.status_code, 200)
        self.assertEqual(ticket_lookup.json()["order_id"], "ORD1024")
        self.assertEqual(ticket_lookup.json()["status"], "Open")

        self.assertEqual(direct_ticket.status_code, 201)
        self.assertEqual(direct_ticket.json()["ticket_id"], "TKT006")
        self.assertEqual(direct_ticket_lookup.status_code, 200)
        self.assertEqual(direct_ticket_lookup.json()["customer_issue"], "Follow-up request")


if __name__ == "__main__":
    unittest.main()
