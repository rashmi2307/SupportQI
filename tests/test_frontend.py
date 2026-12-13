"""Unit tests for the SupportQI Streamlit API client and UI."""

import json
import unittest

import httpx

from app.api_client import SupportQIApiClient, SupportQIApiError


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


if __name__ == "__main__":
    unittest.main()
