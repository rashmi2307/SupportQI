"""SQLite schema definitions and idempotent seed data for SupportQI."""

from pathlib import Path

from database.connection import db_session, resolve_db_path


ORDERS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    product TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

SUPPORT_TICKETS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS support_tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL UNIQUE,
    customer_id TEXT,
    order_id TEXT,
    customer_issue TEXT NOT NULL,
    category TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Open',
    created_at TEXT NOT NULL
);
"""

SEED_ORDERS: tuple[tuple[str, str, str, str, str], ...] = (
    ("ORD1024", "CUST100", "Laptop", "Shipped", "2026-12-13T00:00:00+00:00"),
    ("ORD1025", "CUST101", "Headphones", "Delivered", "2026-12-13T00:00:00+00:00"),
    ("ORD1026", "CUST100", "Keyboard", "Processing", "2026-12-13T00:00:00+00:00"),
    ("ORD1027", "CUST102", "27-inch Monitor", "Delayed", "2026-12-13T00:00:00+00:00"),
    ("ORD1028", "CUST101", "Webcam HD", "Out for Delivery", "2026-12-13T00:00:00+00:00"),
    ("ORD1029", "CUST102", "Ergonomic Mouse", "Cancelled", "2026-12-13T00:00:00+00:00"),
)

SEED_SUPPORT_TICKETS: tuple[
    tuple[str, str, str | None, str, str, str, str], ...
] = (
    (
        "TKT001",
        "CUST100",
        "ORD1024",
        "Delayed delivery",
        "complaint",
        "Open",
        "2026-12-13T00:00:00+00:00",
    ),
    (
        "TKT002",
        "CUST101",
        None,
        "Payment issue",
        "complaint",
        "Open",
        "2026-12-13T00:00:00+00:00",
    ),
    (
        "TKT003",
        "CUST102",
        "ORD1027",
        "Request supervisor review for delayed monitor",
        "human_escalation",
        "Open",
        "2026-12-13T00:00:00+00:00",
    ),
    (
        "TKT004",
        "CUST101",
        "ORD1025",
        "Missing ear cushion replacement sent",
        "complaint",
        "Resolved",
        "2026-12-13T00:00:00+00:00",
    ),
)


def create_tables(db_path: str | Path | None = None) -> None:
    """Create the orders and support_tickets tables if they do not exist."""
    with db_session(db_path) as connection:
        connection.execute(ORDERS_TABLE_SQL)
        connection.execute(SUPPORT_TICKETS_TABLE_SQL)


def seed_database(db_path: str | Path | None = None) -> None:
    """Insert initial orders and support tickets idempotently."""
    with db_session(db_path) as connection:
        connection.executemany(
            """
            INSERT OR IGNORE INTO orders (
                order_id, customer_id, product, status, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            SEED_ORDERS,
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO support_tickets (
                ticket_id, customer_id, order_id, customer_issue, category, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_SUPPORT_TICKETS,
        )


def initialize_database(
    db_path: str | Path | None = None,
    *,
    seed: bool = True,
) -> str | Path:
    """Create database tables and optionally populate seed records."""
    resolved = resolve_db_path(db_path)
    create_tables(resolved)
    if seed:
        seed_database(resolved)
    return resolved
