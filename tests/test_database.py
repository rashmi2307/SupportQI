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
from database.operations import (
    admin_get_order_details,
    create_ticket,
    get_order_details,
    get_ticket,
    list_orders,
    list_tickets,
    validate_order_id,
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
                        ("ORD1027", "CUST102", "27-inch Monitor", "Delayed"),
                        ("ORD1028", "CUST101", "Webcam HD", "Out for Delivery"),
                        ("ORD1029", "CUST102", "Ergonomic Mouse", "Cancelled"),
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
                        ("TKT003", "Request supervisor review for delayed monitor", "Open"),
                        ("TKT004", "Missing ear cushion replacement sent", "Resolved"),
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


class TestDatabaseOperations(unittest.TestCase):
    """Step 2 tests for validated order lookups and ticket creation."""

    def test_validate_order_id_normalizes_and_rejects_malformed_inputs(self) -> None:
        self.assertEqual(validate_order_id("  ord1024 "), "ORD1024")
        for bad_id in ("", "   ", "1024", "ORD12", "ORD1024; DROP TABLE orders;", "TKT001"):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(ValueError):
                    validate_order_id(bad_id)

    def test_get_order_details_enforces_strict_customer_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "orders.db"
            initialize_database(db_path)

            own_order = get_order_details(
                "ord1024",
                customer_id="CUST100",
                db_path=db_path,
            )
            self.assertIsNotNone(own_order)
            assert own_order is not None
            self.assertEqual(own_order["order_id"], "ORD1024")
            self.assertEqual(own_order["product"], "Laptop")
            self.assertEqual(own_order["status"], "Shipped")

            # Another customer's order must not be exposed.
            other_customer_order = get_order_details(
                "ORD1025",
                customer_id="CUST100",
                db_path=db_path,
            )
            self.assertIsNone(other_customer_order)

            # Missing or blank customer_id must be rejected under strict ownership.
            with self.assertRaises(ValueError):
                get_order_details("ORD1024", customer_id="   ", db_path=db_path)

            # Admin lookup can inspect orders across all customers.
            admin_other = admin_get_order_details("ORD1025", db_path=db_path)
            self.assertIsNotNone(admin_other)
            assert admin_other is not None
            self.assertEqual(admin_other["customer_id"], "CUST101")
            self.assertEqual(admin_other["product"], "Headphones")

            all_orders = list_orders(db_path=db_path)
            self.assertEqual(len(all_orders), len(SEED_ORDERS))
            delayed_orders = list_orders(status="delayed", db_path=db_path)
            self.assertEqual([o["order_id"] for o in delayed_orders], ["ORD1027"])

    def test_create_ticket_persists_sequential_ids_and_validates_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "tickets.db"
            initialize_database(db_path)

            first = create_ticket(
                "Delayed delivery on my laptop",
                order_id="ord1024",
                customer_id="CUST100",
                db_path=db_path,
            )
            second = create_ticket(
                "Need human specialist",
                category="human_escalation",
                customer_id="CUST101",
                db_path=db_path,
            )

            self.assertEqual(first["ticket_id"], "TKT005")
            self.assertEqual(first["order_id"], "ORD1024")
            self.assertEqual(first["status"], "Open")
            self.assertEqual(second["ticket_id"], "TKT006")
            self.assertEqual(second["category"], "human_escalation")

            # Persisted across a fresh connection read.
            fetched = get_ticket("tkt005", customer_id="CUST100", db_path=db_path)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched["customer_issue"], "Delayed delivery on my laptop")

            # Cross-customer ticket access is blocked when customer_id is supplied.
            self.assertIsNone(get_ticket("TKT005", customer_id="CUST101", db_path=db_path))

            cust100_tickets = list_tickets(customer_id="CUST100", db_path=db_path)
            self.assertEqual([t["ticket_id"] for t in cust100_tickets], ["TKT001", "TKT005"])

            escalated_tickets = list_tickets(category="human_escalation", db_path=db_path)
            self.assertEqual([t["ticket_id"] for t in escalated_tickets], ["TKT003", "TKT006"])

            resolved_tickets = list_tickets(status="resolved", db_path=db_path)
            self.assertEqual([t["ticket_id"] for t in resolved_tickets], ["TKT004"])

    def test_create_ticket_blocks_attaching_another_customers_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "tickets_isolation.db"
            initialize_database(db_path)

            with self.assertRaises(PermissionError):
                create_ticket(
                    "Trying to inspect another order",
                    order_id="ORD1025",
                    customer_id="CUST100",
                    db_path=db_path,
                )

            with self.assertRaises(ValueError):
                create_ticket("   ", db_path=db_path)


if __name__ == "__main__":
    unittest.main()
