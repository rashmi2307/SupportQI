"""Unit tests for the SupportQI Streamlit API client and UI."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from app.api_client import SupportQIApiClient, SupportQIApiError
from app.streamlit_app import (
    _get_inprocess_client,
    _sync_streamlit_secrets,
    build_api_client,
    ensure_knowledge_base_indexed,
)
from backend.main import create_app
from tests.test_api import FakeStructuredClassifier


class TestSupportQIApiClient(unittest.TestCase):
    """Step 2 tests for the typed httpx FastAPI client."""

    def test_client_calls_all_endpoints_with_expected_payloads_and_headers(self) -> None:
        recorded_requests: list[httpx.Request] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            recorded_requests.append(request)
            path = request.url.path
            if request.method == "GET" and path == "/health":
                return httpx.Response(200, json={"status": "ok", "database": "connected"})
            if request.method == "POST" and path == "/chat":
                body = json.loads(request.content.decode("utf-8"))
                return httpx.Response(
                    200,
                    json={
                        "query": body["query"],
                        "answer": "Shipped",
                        "intent": "order_tracking",
                        "order_id": body.get("order_id") or "ORD1024",
                        "sources": [],
                        "order_details": {"order_id": "ORD1024", "status": "Shipped"},
                        "ticket": None,
                        "escalated": False,
                        "needs_confirmation": body.get("confirmed", False),
                        "missing_info": [],
                    },
                )
            if request.method == "GET" and path == "/orders/ORD1024":
                return httpx.Response(
                    200,
                    json={
                        "order_id": "ORD1024",
                        "customer_id": "CUST100",
                        "product": "Laptop",
                        "status": "Shipped",
                        "updated_at": "2026-12-13T00:00:00+00:00",
                    },
                )
            if request.method == "POST" and path == "/tickets":
                return httpx.Response(
                    201,
                    json={
                        "ticket_id": "TKT005",
                        "customer_id": "CUST100",
                        "order_id": "ORD1024",
                        "customer_issue": "Delayed shipping",
                        "category": "complaint",
                        "status": "Open",
                        "created_at": "2026-12-13T00:00:00+00:00",
                    },
                )
            if request.method == "GET" and path == "/tickets/TKT005":
                return httpx.Response(
                    200,
                    json={
                        "ticket_id": "TKT005",
                        "customer_id": "CUST100",
                        "order_id": "ORD1024",
                        "customer_issue": "Delayed shipping",
                        "category": "complaint",
                        "status": "Open",
                        "created_at": "2026-12-13T00:00:00+00:00",
                    },
                )
            if request.method == "GET" and path == "/tickets":
                return httpx.Response(
                    200,
                    json=[{"ticket_id": "TKT001", "status": "Open"}],
                )
            return httpx.Response(404, json={"detail": "Not found"})

        client = SupportQIApiClient(
            "http://testserver",
            transport=httpx.MockTransport(_handler),
        )

        self.assertEqual(client.check_health(), {"status": "ok", "database": "connected"})

        chat_resp = client.send_chat(
            "Where is ORD1024?",
            customer_id="CUST100",
            order_id="ORD1024",
        )
        self.assertEqual(chat_resp["intent"], "order_tracking")

        order_resp = client.fetch_order("ORD1024", customer_id="CUST100")
        self.assertEqual(order_resp["product"], "Laptop")

        created_ticket = client.create_ticket(
            "Delayed shipping",
            order_id="ORD1024",
            customer_id="CUST100",
        )
        self.assertEqual(created_ticket["ticket_id"], "TKT005")

        fetched_ticket = client.fetch_ticket("TKT005", customer_id="CUST100")
        self.assertEqual(fetched_ticket["status"], "Open")

        tickets = client.fetch_tickets(status="Open", category="complaint")
        self.assertEqual(len(tickets), 1)
        self.assertEqual(recorded_requests[-1].url.params["status"], "Open")
        self.assertEqual(recorded_requests[-1].url.params["category"], "complaint")
        self.assertEqual(recorded_requests[2].headers["x-customer-id"], "CUST100")

    def test_client_raises_structured_errors_on_http_and_connection_failures(self) -> None:
        def _error_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/orders/ORD1025":
                return httpx.Response(404, json={"detail": "Order not found."})
            return httpx.Response(
                422,
                json={"detail": [{"msg": "query must contain non-whitespace text"}]},
            )

        error_client = SupportQIApiClient(
            "http://testserver",
            transport=httpx.MockTransport(_error_handler),
        )
        with self.assertRaises(SupportQIApiError) as not_found_ctx:
            error_client.fetch_order("ORD1025", customer_id="CUST100")
        self.assertEqual(not_found_ctx.exception.status_code, 404)
        self.assertEqual(str(not_found_ctx.exception), "Order not found.")

        with self.assertRaises(SupportQIApiError) as validation_ctx:
            error_client.send_chat("   ")
        self.assertEqual(validation_ctx.exception.status_code, 422)
        self.assertIn("non-whitespace", str(validation_ctx.exception))

        def _offline_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=request)

        offline_client = SupportQIApiClient(
            "http://127.0.0.1:8000",
            transport=httpx.MockTransport(_offline_handler),
        )
        with self.assertRaises(SupportQIApiError) as offline_ctx:
            offline_client.check_health()
        self.assertIsNone(offline_ctx.exception.status_code)
        self.assertIn("Unable to reach backend", str(offline_ctx.exception))


class TestCustomerChatUI(unittest.TestCase):
    """Step 3 Streamlit AppTest checks for the Customer Support Chat UI."""

    @staticmethod
    def _build_mock_client() -> SupportQIApiClient:
        def _handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if request.method == "GET" and path == "/health":
                return httpx.Response(200, json={"status": "ok", "database": "connected"})
            if request.method == "GET" and path == "/orders/ORD1024":
                return httpx.Response(
                    200,
                    json={
                        "order_id": "ORD1024",
                        "customer_id": "CUST100",
                        "product": "Laptop",
                        "status": "Shipped",
                        "updated_at": "2026-12-13T00:00:00+00:00",
                    },
                )
            if request.method == "GET" and path == "/orders/ORD1025":
                return httpx.Response(404, json={"detail": "Order not found."})
            if request.method == "GET" and path == "/admin/orders":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "order_id": "ORD1024",
                            "customer_id": "CUST100",
                            "product": "Laptop",
                            "status": "Shipped",
                            "updated_at": "2026-12-13T00:00:00+00:00",
                        },
                        {
                            "order_id": "ORD1025",
                            "customer_id": "CUST101",
                            "product": "Headphones",
                            "status": "Delivered",
                            "updated_at": "2026-12-13T00:00:00+00:00",
                        },
                    ],
                )
            if request.method == "GET" and path == "/admin/orders/ORD1024":
                return httpx.Response(
                    200,
                    json={
                        "order_id": "ORD1024",
                        "customer_id": "CUST100",
                        "product": "Laptop",
                        "status": "Shipped",
                        "updated_at": "2026-12-13T00:00:00+00:00",
                    },
                )
            if request.method == "GET" and path == "/admin/orders/ORD1025":
                return httpx.Response(
                    200,
                    json={
                        "order_id": "ORD1025",
                        "customer_id": "CUST101",
                        "product": "Headphones",
                        "status": "Delivered",
                        "updated_at": "2026-12-13T00:00:00+00:00",
                    },
                )
            if request.method == "GET" and path == "/admin/orders/ORD9999":
                return httpx.Response(404, json={"detail": "Order not found."})
            if request.method == "GET" and path == "/tickets":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "ticket_id": "TKT001",
                            "customer_id": "CUST100",
                            "order_id": "ORD1024",
                            "customer_issue": "Delayed delivery",
                            "category": "complaint",
                            "status": "Open",
                            "created_at": "2026-12-13T00:00:00+00:00",
                        },
                        {
                            "ticket_id": "TKT003",
                            "customer_id": "CUST102",
                            "order_id": "ORD1027",
                            "customer_issue": "Supervisor review",
                            "category": "human_escalation",
                            "status": "Open",
                            "created_at": "2026-12-13T00:00:00+00:00",
                        },
                        {
                            "ticket_id": "TKT004",
                            "customer_id": "CUST101",
                            "order_id": "ORD1025",
                            "customer_issue": "Ear cushion replaced",
                            "category": "complaint",
                            "status": "Resolved",
                            "created_at": "2026-12-13T00:00:00+00:00",
                        },
                    ],
                )
            if request.method == "GET" and path == "/tickets/TKT001":
                return httpx.Response(
                    200,
                    json={
                        "ticket_id": "TKT001",
                        "customer_id": "CUST100",
                        "order_id": "ORD1024",
                        "customer_issue": "Delayed delivery",
                        "category": "complaint",
                        "status": "Open",
                        "created_at": "2026-12-13T00:00:00+00:00",
                    },
                )
            if request.method == "POST" and path == "/tickets":
                return httpx.Response(
                    201,
                    json={
                        "ticket_id": "TKT005",
                        "customer_id": "CUST100",
                        "order_id": "ORD1024",
                        "customer_issue": "New admin ticket",
                        "category": "complaint",
                        "status": "Open",
                        "created_at": "2026-12-13T00:00:00+00:00",
                    },
                )

            if request.method == "POST" and request.url.path == "/chat":
                body = json.loads(request.content.decode("utf-8"))
                query = body["query"].lower()
                if "return policy" in query:
                    return httpx.Response(
                        200,
                        json={
                            "query": body["query"],
                            "answer": "Items can be returned within 30 days.",
                            "intent": "knowledge_query",
                            "order_id": None,
                            "sources": [{"source": "return_policy.pdf", "page": 1}],
                            "order_details": None,
                            "ticket": None,
                            "escalated": False,
                            "needs_confirmation": False,
                            "missing_info": [],
                        },
                    )
                if "human" in query:
                    return httpx.Response(
                        200,
                        json={
                            "query": body["query"],
                            "answer": "Escalated under ticket TKT005.",
                            "intent": "human_escalation",
                            "order_id": None,
                            "sources": [],
                            "order_details": None,
                            "ticket": {
                                "ticket_id": "TKT005",
                                "status": "Open",
                                "category": "human_escalation",
                                "order_id": None,
                            },
                            "escalated": True,
                            "needs_confirmation": False,
                            "missing_info": [],
                        },
                    )
                if "delayed" in query and not body.get("order_id"):
                    return httpx.Response(
                        200,
                        json={
                            "query": body["query"],
                            "answer": "Please provide your order ID.",
                            "intent": "complaint",
                            "order_id": None,
                            "sources": [],
                            "order_details": None,
                            "ticket": None,
                            "escalated": False,
                            "needs_confirmation": False,
                            "missing_info": ["order_id"],
                        },
                    )
                if body.get("order_id") == "ORD1024" and "delayed" in query:
                    return httpx.Response(
                        200,
                        json={
                            "query": body["query"],
                            "answer": "Created ticket TKT006.",
                            "intent": "complaint",
                            "order_id": "ORD1024",
                            "sources": [],
                            "order_details": None,
                            "ticket": {
                                "ticket_id": "TKT006",
                                "status": "Open",
                                "category": "complaint",
                                "order_id": "ORD1024",
                            },
                            "escalated": False,
                            "needs_confirmation": False,
                            "missing_info": [],
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "query": body["query"],
                        "answer": "Order ORD1024 (Laptop) is Shipped.",
                        "intent": "order_tracking",
                        "order_id": "ORD1024",
                        "sources": [],
                        "order_details": {
                            "order_id": "ORD1024",
                            "product": "Laptop",
                            "status": "Shipped",
                        },
                        "ticket": None,
                        "escalated": False,
                        "needs_confirmation": False,
                        "missing_info": [],
                    },
                )

            return httpx.Response(404, json={"detail": "Not found"})

        return SupportQIApiClient(
            "http://testserver",
            transport=httpx.MockTransport(_handler),
        )

    def test_chat_displays_rag_sources_ticket_confirmation_and_escalation(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["_test_api_client"] = self._build_mock_client()
        at.run(timeout=10)

        self.assertFalse(at.exception)
        self.assertTrue(any("OK" in s.value for s in at.sidebar.success))

        # 1. Knowledge query renders answer and source reference.
        at.chat_input[0].set_value("What is your return policy?").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["messages"]), 2)
        self.assertTrue(any("30 days" in m.value for m in at.markdown))
        self.assertTrue(any("return_policy.pdf" in m.value for m in at.markdown))

        # 2. Multi-turn delayed-order complaint carries missing order_id across turns.
        at.chat_input[0].set_value("I want to raise a complaint about my delayed order.").run()
        at.chat_input[0].set_value("ORD1024").run()
        self.assertTrue(any("TKT006" in s.value for s in at.success))

        # 3. Human escalation renders both ticket confirmation and escalation banner.
        at.chat_input[0].set_value("Connect me to a human").run()
        self.assertTrue(any("TKT005" in s.value for s in at.success))
        self.assertTrue(any("Escalated" in w.value for w in at.warning))

    def test_admin_dashboard_renders_metrics_tickets_and_direct_lookups(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["_test_api_client"] = self._build_mock_client()
        at.run(timeout=10)

        next(b for b in at.button if b.label == "Admin Dashboard").click().run(timeout=20)
        self.assertFalse(at.exception)

        metric_values = {m.label: m.value for m in at.metric}
        self.assertEqual(metric_values["Total Tickets"], "3")
        self.assertEqual(metric_values["Open Tickets"], "2")
        self.assertEqual(metric_values["Human Escalations"], "1")
        self.assertEqual(metric_values["Resolved Tickets"], "1")
        self.assertEqual(len(at.dataframe), 2)

        # Lookup buttons are removed; pressing Enter (on_change) triggers lookup directly.
        button_labels = {b.label for b in at.button}
        self.assertNotIn("Check Order", button_labels)
        self.assertNotIn("Lookup Ticket", button_labels)

        # Admin lookup succeeds for CUST100's order (ORD1024) AND CUST101's order (ORD1025).
        at.text_input("admin_order_id").set_value("ORD1024").run(timeout=10)
        self.assertTrue(any("ORD1024" in s.value and "CUST100" in s.value for s in at.success))

        # Performing a ticket lookup keeps the previous order lookup result visible.
        at.text_input("admin_ticket_id").set_value("TKT001").run(timeout=10)
        self.assertTrue(any("ORD1024" in s.value and "Shipped" in s.value for s in at.success))
        self.assertTrue(any("TKT001" in s.value and "Delayed delivery" in s.value for s in at.success))

        # Admin can also look up another customer's order (ORD1025) while ticket lookup stays visible.
        at.text_input("admin_order_id").set_value("ORD1025").run(timeout=10)
        self.assertTrue(any("ORD1025" in s.value and "CUST101" in s.value for s in at.success))
        self.assertTrue(any("TKT001" in s.value and "Delayed delivery" in s.value for s in at.success))

        # Clicking Refresh clears lookup results and inputs.
        next(b for b in at.button if b.label == "Refresh").click().run(timeout=10)
        self.assertFalse(any("ORD1025" in s.value for s in at.success))
        self.assertFalse(any("TKT001" in s.value for s in at.success))
        self.assertEqual(at.text_input("admin_order_id").value, "")
        self.assertEqual(at.text_input("admin_ticket_id").value, "")

        # Unknown order ID returns 404 error.
        at.text_input("admin_order_id").set_value("ORD9999").run(timeout=10)
        self.assertTrue(any("Order not found." in e.value for e in at.error))

    def test_streamlit_portal_end_to_end_with_fastapi_and_sqlite(self) -> None:
        fake_chunks = [
            Document(
                page_content="Returns are accepted within 30 days.",
                metadata={"source": "return_policy.pdf", "page": 0},
            )
        ]
        app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"

        with tempfile.TemporaryDirectory() as tmp_dir:
            backend_app = create_app(
                db_path=Path(tmp_dir) / "full_e2e.db",
                classifier_model=FakeStructuredClassifier(),
                rag_chat_model=RunnableLambda(
                    lambda _prompt: AIMessage(
                        content="Returns are accepted within 30 days."
                    )
                ),
            )
            with patch("agent.nodes.retrieve_relevant_chunks", return_value=fake_chunks):
                with TestClient(backend_app) as fastapi_client:
                    def _bridge(request: httpx.Request) -> httpx.Response:
                        resp = fastapi_client.request(
                            request.method,
                            request.url.raw_path.decode("ascii"),
                            headers=dict(request.headers),
                            content=request.content,
                        )
                        return httpx.Response(
                            resp.status_code,
                            headers=resp.headers,
                            content=resp.content,
                        )

                    bridged_client = SupportQIApiClient(
                        "http://testserver",
                        transport=httpx.MockTransport(_bridge),
                    )
                    at = AppTest.from_file(str(app_path))
                    at.session_state["_test_api_client"] = bridged_client
                    at.run(timeout=15)

                    # Ask a policy question (RAG), track order ORD1024, and file a complaint.
                    at.chat_input[0].set_value("What is your return policy?").run(timeout=10)
                    self.assertTrue(any("return_policy.pdf" in m.value for m in at.markdown))

                    at.chat_input[0].set_value("Where is my order ORD1024?").run(timeout=10)
                    self.assertTrue(
                        any(m.label == "Status" and m.value == "Shipped" for m in at.metric)
                    )

                    at.chat_input[0].set_value(
                        "I want to raise a complaint about my delayed order."
                    ).run(timeout=10)
                    at.chat_input[0].set_value("ORD1024").run(timeout=10)
                    self.assertTrue(any("TKT005" in s.value for s in at.success))

                    # Test refund confirmation button flow -> creates TKT006.
                    at.chat_input[0].set_value("Give me a refund for ORD1024").run(timeout=10)
                    next(b for b in at.button if b.label == "Confirm Request").click().run(
                        timeout=10
                    )
                    self.assertTrue(any("TKT006" in s.value for s in at.success))

                    # Switch to Admin Dashboard via button and verify total tickets reflects TKT001..TKT006.
                    next(b for b in at.button if b.label == "Admin Dashboard").click().run(timeout=20)
                    self.assertFalse(at.exception)
                    metrics = {m.label: m.value for m in at.metric}
                    self.assertEqual(metrics["Total Tickets"], "6")
                    self.assertEqual(metrics["Open Tickets"], "5")


class TestCloudDeploymentHelpers(unittest.TestCase):
    """Verify Option B in-process FastAPI fallback, secret syncing, and auto-indexing."""

    def test_sync_streamlit_secrets_populates_missing_env_vars(self) -> None:
        import os

        with patch.dict(os.environ, {}, clear=True):
            with patch(
                "app.streamlit_app.st.secrets",
                {"GOOGLE_API_KEY": "secret-key", "SUPPORTQI_API_URL": "http://127.0.0.1:8000"},
            ):
                _sync_streamlit_secrets()
                self.assertEqual(os.environ.get("GOOGLE_API_KEY"), "secret-key")
                self.assertEqual(os.environ.get("SUPPORTQI_API_URL"), "http://127.0.0.1:8000")

    def test_build_api_client_falls_back_to_inprocess_fastapi_when_offline(self) -> None:
        _get_inprocess_client.clear()
        with patch(
            "app.api_client.SupportQIApiClient.check_health",
            side_effect=SupportQIApiError("offline"),
        ):
            client, is_inprocess = build_api_client("http://127.0.0.1:8999")

        self.assertTrue(is_inprocess)
        self.assertEqual(client.check_health(), {"status": "ok", "database": "connected"})
        order = client.fetch_admin_order("ORD1024")
        self.assertEqual(order["product"], "Laptop")

    def test_auto_indexing_skips_without_key_and_ingests_when_empty(self) -> None:
        import os

        ensure_knowledge_base_indexed.clear()
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ensure_knowledge_base_indexed(), 0)

        ensure_knowledge_base_indexed.clear()
        fake_store = type("FakeStore", (), {"_collection": type("Col", (), {"count": lambda self: 0})()})()
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "dummy"}, clear=True):
            with patch("rag.vector_store.get_vector_store", return_value=fake_store):
                with patch("rag.ingestion.ingest_pdfs", return_value=12) as mock_ingest:
                    self.assertEqual(ensure_knowledge_base_indexed(), 12)
                    mock_ingest.assert_called_once()


if __name__ == "__main__":
    unittest.main()
