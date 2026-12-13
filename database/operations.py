"""Validated, access-controlled SQLite operations for orders and support tickets."""

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Any

from database.connection import db_session
from database.models import initialize_database


ORDER_ID_PATTERN = re.compile(r"^ORD\d{4,}$")
TICKET_ID_PATTERN = re.compile(r"^TKT(\d+)$")


def validate_order_id(order_id: str) -> str:
    """Normalize and validate an order ID (e.g. 'ORD1024')."""
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("Invalid order ID format. Expected format like 'ORD1024'.")

    normalized = order_id.strip().upper()
    if not ORDER_ID_PATTERN.fullmatch(normalized):
        raise ValueError(
            f"Invalid order ID '{order_id.strip()}'. Expected format like 'ORD1024'."
        )
    return normalized


def validate_customer_id(customer_id: str) -> str:
    """Normalize and validate a required customer ID."""
    if not isinstance(customer_id, str) or not customer_id.strip():
        raise ValueError("customer_id is required for this operation.")
    return customer_id.strip()


def _ensure_database_ready(db_path: str | Path | None = None) -> None:
    """Create and seed tables automatically if the target database is uninitialized."""
    with db_session(db_path) as connection:
        existing_tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    if not {"orders", "support_tickets"}.issubset(existing_tables):
        initialize_database(db_path, seed=True)


def _next_ticket_id(connection: sqlite3.Connection) -> str:
    """Compute the next sequential ticket ID (e.g. TKT003) inside an active transaction."""
    rows = connection.execute("SELECT ticket_id FROM support_tickets").fetchall()
    max_num = 0
    for row in rows:
        match = TICKET_ID_PATTERN.fullmatch(row["ticket_id"])
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"TKT{max_num + 1:03d}"


def get_order_details(
    order_id: str,
    *,
    customer_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Look up an order with strict customer ownership enforcement."""
    normalized_order_id = validate_order_id(order_id)
    normalized_customer_id = validate_customer_id(customer_id)
    _ensure_database_ready(db_path)

    with db_session(db_path) as connection:
        row = connection.execute(
            """
            SELECT order_id, customer_id, product, status, updated_at
            FROM orders
            WHERE order_id = ? AND customer_id = ?
            """,
            (normalized_order_id, normalized_customer_id),
        ).fetchone()

    return dict(row) if row is not None else None


def admin_get_order_details(
    order_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Look up any customer's order by ID for admin operations."""
    normalized_order_id = validate_order_id(order_id)
    _ensure_database_ready(db_path)

    with db_session(db_path) as connection:
        row = connection.execute(
            """
            SELECT order_id, customer_id, product, status, updated_at
            FROM orders
            WHERE order_id = ?
            """,
            (normalized_order_id,),
        ).fetchone()

    return dict(row) if row is not None else None


def _query_filtered_rows(
    *,
    table: str,
    columns: str,
    order_by: str,
    customer_id: str | None = None,
    status: str | None = None,
    category: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run a parameterized SELECT with optional customer, status, and category filters."""
    _ensure_database_ready(db_path)

    clauses: list[str] = []
    params: list[str] = []
    if customer_id is not None:
        clauses.append("customer_id = ?")
        params.append(validate_customer_id(customer_id))
    if isinstance(status, str) and status.strip():
        clauses.append("LOWER(status) = LOWER(?)")
        params.append(status.strip())
    if isinstance(category, str) and category.strip():
        clauses.append("LOWER(category) = LOWER(?)")
        params.append(category.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT {columns} FROM {table} {where_sql} ORDER BY {order_by}"

    with db_session(db_path) as connection:
        rows = connection.execute(query, tuple(params)).fetchall()

    return [dict(row) for row in rows]


def list_orders(
    *,
    customer_id: str | None = None,
    status: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List orders across all customers with optional customer/status filters."""
    return _query_filtered_rows(
        table="orders",
        columns="order_id, customer_id, product, status, updated_at",
        order_by="order_id ASC",
        customer_id=customer_id,
        status=status,
        db_path=db_path,
    )


def create_ticket(
    customer_issue: str,
    *,
    category: str = "complaint",
    order_id: str | None = None,
    customer_id: str | None = None,
    status: str = "Open",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate inputs, generate a sequential ticket ID, and persist to SQLite."""
    if not isinstance(customer_issue, str) or not customer_issue.strip():
        raise ValueError("customer_issue must contain text")
    if not isinstance(category, str) or not category.strip():
        raise ValueError("category must contain text")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("status must contain text")

    cleaned_customer_id = (
        customer_id.strip()
        if isinstance(customer_id, str) and customer_id.strip()
        else None
    )
    if isinstance(order_id, str) and order_id.strip():
        cleaned_order_id: str | None = validate_order_id(order_id)
    elif order_id is None or (isinstance(order_id, str) and not order_id.strip()):
        cleaned_order_id = None
    else:
        raise ValueError("order_id must be a string or None")

    _ensure_database_ready(db_path)
    created_at = datetime.now(timezone.utc).isoformat()

    with db_session(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")

        if cleaned_order_id is not None and cleaned_customer_id is not None:
            order_row = connection.execute(
                "SELECT customer_id FROM orders WHERE order_id = ?",
                (cleaned_order_id,),
            ).fetchone()
            if (
                order_row is not None
                and order_row["customer_id"] != cleaned_customer_id
            ):
                raise PermissionError(
                    "Unable to associate ticket with the specified order ID."
                )

        ticket_id = _next_ticket_id(connection)
        connection.execute(
            """
            INSERT INTO support_tickets (
                ticket_id, customer_id, order_id, customer_issue, category, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                cleaned_customer_id,
                cleaned_order_id,
                customer_issue.strip(),
                category.strip(),
                status.strip(),
                created_at,
            ),
        )
        saved_row = connection.execute(
            """
            SELECT ticket_id, customer_id, order_id, customer_issue, category, status, created_at
            FROM support_tickets
            WHERE ticket_id = ?
            """,
            (ticket_id,),
        ).fetchone()

    return dict(saved_row)


def get_ticket(
    ticket_id: str,
    *,
    customer_id: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Fetch a support ticket by ID, optionally scoped to customer ownership."""
    if not isinstance(ticket_id, str) or not ticket_id.strip():
        raise ValueError("ticket_id must contain text")

    normalized_ticket_id = ticket_id.strip().upper()
    _ensure_database_ready(db_path)

    with db_session(db_path) as connection:
        if customer_id is not None:
            normalized_customer_id = validate_customer_id(customer_id)
            row = connection.execute(
                """
                SELECT ticket_id, customer_id, order_id, customer_issue, category, status, created_at
                FROM support_tickets
                WHERE ticket_id = ? AND customer_id = ?
                """,
                (normalized_ticket_id, normalized_customer_id),
            ).fetchone()
        else:
            row = connection.execute(
                """
                SELECT ticket_id, customer_id, order_id, customer_issue, category, status, created_at
                FROM support_tickets
                WHERE ticket_id = ?
                """,
                (normalized_ticket_id,),
            ).fetchone()

    return dict(row) if row is not None else None


def list_tickets(
    *,
    customer_id: str | None = None,
    status: str | None = None,
    category: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List support tickets ordered by creation order with optional filters."""
    return _query_filtered_rows(
        table="support_tickets",
        columns="ticket_id, customer_id, order_id, customer_issue, category, status, created_at",
        order_by="id ASC",
        customer_id=customer_id,
        status=status,
        category=category,
        db_path=db_path,
    )
