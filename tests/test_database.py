"""Unit tests for SQLite schema, seeding, and database operations."""

from pathlib import Path
import tempfile
import unittest

from database.connection import db_session
from database.models import (
    SEED_ORDERS,
    SEED_SUPPORT_TICKETS,
    initialize_database,
)


class TestDatabaseSchemaAndSeeding(unittest.TestCase):
    """Step 1 tests for SQLite tables and idempotent seeding."""

    def test_initialize_database_creates_tables_and_seeds_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test_supportqi.db"
            resolved = initialize_database(db_path)
            self.assertEqual(resolved, db_path.resolve())

            with db_session(db_path) as conn:
                tables = {
                    row["name"]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                self.assertIn("orders", tables)
                self.assertIn("support_tickets", tables)

                orders = conn.execute(
                    "SELECT order_id, customer_id, product, status FROM orders ORDER BY order_id"
                ).fetchall()
                self.assertEqual(
                    [(r["order_id"], r["customer_id"], r["product"], r["status"]) for r in orders],
                    [
                        ("ORD1024", "CUST100", "Laptop", "Shipped"),
                        ("ORD1025", "CUST101", "Headphones", "Delivered"),
                        ("ORD1026", "CUST100", "Keyboard", "Processing"),
                    ],
                )

                tickets = conn.execute(
                    "SELECT ticket_id, customer_issue, status FROM support_tickets ORDER BY ticket_id"
                ).fetchall()
                self.assertEqual(
                    [(r["ticket_id"], r["customer_issue"], r["status"]) for r in tickets],
                    [
                        ("TKT001", "Delayed delivery", "Open"),
                        ("TKT002", "Payment issue", "Open"),
                    ],
                )

    def test_initialize_database_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test_supportqi.db"
            initialize_database(db_path)
            initialize_database(db_path)

            with db_session(db_path) as conn:
                order_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
                ticket_count = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]

            self.assertEqual(order_count, len(SEED_ORDERS))
            self.assertEqual(ticket_count, len(SEED_SUPPORT_TICKETS))

    def test_initialize_database_without_seed_leaves_tables_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "empty.db"
            initialize_database(db_path, seed=False)

            with db_session(db_path) as conn:
                order_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
                ticket_count = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]

            self.assertEqual(order_count, 0)
            self.assertEqual(ticket_count, 0)


if __name__ == "__main__":
    unittest.main()
