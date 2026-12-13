"""Order-lookup and support-ticket tools for the SupportQI agent."""

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


DEFAULT_ORDERS: dict[str, dict[str, Any]] = {
    "ORD1024": {
        "order_id": "ORD1024",
        "customer_name": "Alex Morgan",
        "item": "ProBook 14 Laptop",
        "status": "In Transit",
        "carrier": "BlueDart Express",
        "estimated_delivery": "2026-12-15",
    },
    "ORD1025": {
        "order_id": "ORD1025",
        "customer_name": "Priya Nair",
        "item": "Wireless Noise-Canceling Headphones",
        "status": "Delivered",
        "carrier": "Delhivery",
        "estimated_delivery": "2026-12-10",
    },
    "ORD1026": {
        "order_id": "ORD1026",
        "customer_name": "Samir Patel",
        "item": "USB-C Docking Station",
        "status": "Processing",
        "carrier": "Pending Dispatch",
        "estimated_delivery": "2026-12-18",
    },
}

DEFAULT_TICKET_PRIORITIES: dict[str, str] = {
    "complaint": "medium",
    "human_escalation": "high",
}

DEFAULT_TICKETS: list[dict[str, Any]] = []


def lookup_order(
    order_id: str,
    *,
    orders_store: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Look up order details by normalized order ID from the active order store."""
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must contain text")

    normalized_id = order_id.strip().upper()
    store = orders_store if orders_store is not None else DEFAULT_ORDERS
    record = store.get(normalized_id)
    if record is None:
        return None

    return {"order_id": normalized_id, **dict(record)}


def create_support_ticket(
    query: str,
    category: str,
    *,
    order_id: str | None = None,
    priority: str | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create and record a structured support ticket for complaints or escalations."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must contain text")
    if not isinstance(category, str) or not category.strip():
        raise ValueError("category must contain text")

    normalized_category = category.strip()
    resolved_priority = (
        priority.strip()
        if isinstance(priority, str) and priority.strip()
        else DEFAULT_TICKET_PRIORITIES.get(normalized_category, "medium")
    )
    cleaned_order_id = (
        order_id.strip().upper()
        if isinstance(order_id, str) and order_id.strip()
        else None
    )

    ticket = {
        "ticket_id": f"TKT-{uuid4().hex[:8].upper()}",
        "category": normalized_category,
        "priority": resolved_priority,
        "status": "open",
        "order_id": cleaned_order_id,
        "summary": query.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    target_store = ticket_store if ticket_store is not None else DEFAULT_TICKETS
    target_store.append(dict(ticket))
    return ticket
