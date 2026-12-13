"""Integration tests for the SupportQI FastAPI backend."""

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.main import create_app
from backend.schemas import ChatRequest, CreateTicketRequest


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


if __name__ == "__main__":
    unittest.main()
