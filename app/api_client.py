"""Typed httpx client for communicating with the SupportQI FastAPI backend."""

import os
from typing import Any

import httpx


DEFAULT_BACKEND_URL = os.getenv("SUPPORTQI_API_URL", "http://127.0.0.1:8000")


class SupportQIApiError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error status."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_error_detail(response: httpx.Response) -> str:
    """Extract a readable message from FastAPI/Pydantic error payloads."""
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"

    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list) and detail:
            messages = [
                str(item.get("msg", item)) if isinstance(item, dict) else str(item)
                for item in detail
            ]
            return "; ".join(messages)
        return str(detail)

    return response.text.strip() or f"HTTP {response.status_code}"


class SupportQIApiClient:
    """Thin HTTP client separating the Streamlit frontend from backend logic."""

    def __init__(
        self,
        base_url: str = DEFAULT_BACKEND_URL,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url must contain a valid URL")
        self.base_url = cleaned
        self.timeout = timeout
        self.transport = transport

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                transport=self.transport,
            ) as client:
                response = client.request(
                    method,
                    path,
                    json=json,
                    params=params,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise SupportQIApiError(
                f"Unable to reach backend at {self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise SupportQIApiError(
                _extract_error_detail(response),
                status_code=response.status_code,
            )
        return response.json()

    @staticmethod
    def _customer_headers(customer_id: str | None) -> dict[str, str]:
        if isinstance(customer_id, str) and customer_id.strip():
            return {"X-Customer-Id": customer_id.strip()}
        return {}

    def check_health(self) -> dict[str, Any]:
        """Check FastAPI and SQLite readiness via GET /health."""
        return self._request("GET", "/health")

    def send_chat(
        self,
        query: str,
        *,
        customer_id: str | None = None,
        order_id: str | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """Send a customer query to POST /chat."""
        payload: dict[str, Any] = {
            "query": query,
            "confirmed": confirmed,
        }
        if isinstance(customer_id, str) and customer_id.strip():
            payload["customer_id"] = customer_id.strip()
        if isinstance(order_id, str) and order_id.strip():
            payload["order_id"] = order_id.strip()

        return self._request(
            "POST",
            "/chat",
            json=payload,
            headers=self._customer_headers(customer_id),
        )

    def fetch_order(
        self,
        order_id: str,
        *,
        customer_id: str,
    ) -> dict[str, Any]:
        """Look up an order via GET /orders/{order_id} with strict customer header."""
        cleaned_order_id = order_id.strip()
        if not cleaned_order_id:
            raise ValueError("order_id must contain text")
        if not isinstance(customer_id, str) or not customer_id.strip():
            raise ValueError("customer_id must contain text")

        return self._request(
            "GET",
            f"/orders/{cleaned_order_id}",
            headers=self._customer_headers(customer_id),
        )

    def fetch_admin_order(self, order_id: str) -> dict[str, Any]:
        """Look up any customer's order via GET /admin/orders/{order_id}."""
        cleaned_order_id = order_id.strip()
        if not cleaned_order_id:
            raise ValueError("order_id must contain text")

        return self._request("GET", f"/admin/orders/{cleaned_order_id}")

    def fetch_admin_orders(
        self,
        *,
        customer_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """List orders across all customers via GET /admin/orders."""
        params: dict[str, str] = {}
        if isinstance(customer_id, str) and customer_id.strip():
            params["customer_id"] = customer_id.strip()
        if isinstance(status, str) and status.strip():
            params["status"] = status.strip()

        return self._request("GET", "/admin/orders", params=params or None)

    def create_ticket(
        self,
        customer_issue: str,
        *,
        category: str = "complaint",
        order_id: str | None = None,
        customer_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a support ticket via POST /tickets."""
        payload: dict[str, Any] = {
            "customer_issue": customer_issue,
            "category": category,
        }
        if isinstance(order_id, str) and order_id.strip():
            payload["order_id"] = order_id.strip()
        if isinstance(customer_id, str) and customer_id.strip():
            payload["customer_id"] = customer_id.strip()

        return self._request(
            "POST",
            "/tickets",
            json=payload,
            headers=self._customer_headers(customer_id),
        )

    def fetch_ticket(
        self,
        ticket_id: str,
        *,
        customer_id: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve a single ticket via GET /tickets/{ticket_id}."""
        cleaned_ticket_id = ticket_id.strip()
        if not cleaned_ticket_id:
            raise ValueError("ticket_id must contain text")

        return self._request(
            "GET",
            f"/tickets/{cleaned_ticket_id}",
            headers=self._customer_headers(customer_id),
        )

    def fetch_tickets(
        self,
        *,
        customer_id: str | None = None,
        status: str | None = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """List tickets via GET /tickets with optional filters."""
        params: dict[str, str] = {}
        if isinstance(status, str) and status.strip():
            params["status"] = status.strip()
        if isinstance(category, str) and category.strip():
            params["category"] = category.strip()

        return self._request(
            "GET",
            "/tickets",
            params=params or None,
            headers=self._customer_headers(customer_id),
        )
