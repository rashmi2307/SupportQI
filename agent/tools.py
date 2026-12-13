"""SQLite-backed order-lookup and support-ticket tools for the SupportQI agent."""

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from database.operations import (
    create_ticket as db_create_ticket,
    get_order_details as db_get_order_details,
)


DEFAULT_ORDERS: dict[str, dict[str, Any]] = {
    "ORD1024": {
        "order_id": "ORD1024",
        "customer_id": "CUST100",
        "product": "Laptop",
        "item": "Laptop",
        "status": "Shipped",
    },
    "ORD1025": {
        "order_id": "ORD1025",
        "customer_id": "CUST101",
        "product": "Headphones",
        "item": "Headphones",
        "status": "Delivered",
    },
    "ORD1026": {
        "order_id": "ORD1026",
        "customer_id": "CUST100",
        "product": "Keyboard",
        "item": "Keyboard",
        "status": "Processing",
    },
}

DEFAULT_TICKET_PRIORITIES: dict[str, str] = {
    "complaint": "medium",
    "human_escalation": "high",
}

DEFAULT_TICKETS: list[dict[str, Any]] = []


def get_order_details(
    order_id: str,
    *,
    customer_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Query SQLite for order details with strict customer ownership enforcement."""
    return db_get_order_details(
        order_id,
        customer_id=customer_id,
        db_path=db_path,
    )


def lookup_order(
    order_id: str,
    *,
    customer_id: str | None = None,
    db_path: str | Path | None = None,
    orders_store: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Look up order details from SQLite (or an explicit test store override)."""
    if orders_store is not None:
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError("order_id must contain text")
        normalized_id = order_id.strip().upper()
        record = orders_store.get(normalized_id)
        if record is None:
            return None
        return {"order_id": normalized_id, **dict(record)}

    return get_order_details(
        order_id,
        customer_id=customer_id or "",
        db_path=db_path,
    )


def create_support_ticket(
    query: str,
    category: str,
    *,
    order_id: str | None = None,
    customer_id: str | None = None,
    priority: str | None = None,
    db_path: str | Path | None = None,
    ticket_store: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create and persist a support ticket in SQLite (or an explicit list override)."""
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

    if ticket_store is not None:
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
        ticket_store.append(dict(ticket))
        return ticket

    saved = db_create_ticket(
        query,
        category=normalized_category,
        order_id=order_id,
        customer_id=customer_id,
        db_path=db_path,
    )
    saved["priority"] = resolved_priority
    return saved
